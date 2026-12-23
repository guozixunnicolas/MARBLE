"""
Grid-search MARBLE probes on cached features (see extract.py): every setting of a grid file, on every encoder
layer and on MARBLE's learned layer weighted sum, trained in stacks of probes at once (see stacked.py).

Usage (from the MARBLE root):
    python -m marble.grid_search.run -c configs/probe.MERT-v1-95M.GS.yaml --grid configs/grid_search/jukemir.yaml \
        --cache_dir <cache_root>/GS/MERT-v1-95M --out <results_root>/GS/MERT-v1-95M
Writes <out>/results.json and <out>/curves.pt (validation curves of every probe).
"""
import argparse
import copy
import json
import math
import time
from functools import partial
from pathlib import Path
from typing import Iterable, Iterator

import torch
from torch.utils.data import DataLoader, Dataset

from marble.core.utils import instantiate_from_config
from marble.grid_search.extract import SPLITS, git_state, load_split
from marble.grid_search.utils import (get_all_probe_settings, group_batchable_settings, load_yaml, merge_cfg,
                                      validation_summary)
from marble.grid_search.scoring import (FRAME_TEST_DECODING, LOSSES, VALIDATE_PER_SONG, TrackMerger, metric_score,
                                        monitor_factory)
from marble.grid_search.stacked import (ProbeGroup, StackedAdam, StackedEarlyStop, StackedPlateau, StackedProbes,
                                        train_stacks)


def zscore_stats(train: dict, per_frame_task: bool, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Mean and standard deviation of every feature over the training split, as sklearn's StandardScaler: population
    standard deviation, 1 for features without variance.
    Input:
        train: the training split of the cache (extract.load_split)
        per_frame_task: True for a frame-level cache, whose statistics come from its saved frame sums
        device: where to put the result
    Output:
        mean, std: [L, H] float32, on device
    """
    if per_frame_task:                                               # sums over every training frame
        frames = train["feats"].shape[0] * train["feats"].shape[2]
        mean = train["frame_sum"] / frames
        std = (train["frame_sq_sum"] / frames - mean.square()).clamp(min=0).sqrt()
    else:
        feats = train["feats"].double()
        mean, std = feats.mean(dim=0), feats.std(dim=0, unbiased=False)
    std[std < 10 * torch.finfo(torch.float64).eps] = 1.0               # StandardScaler's zero-variance rule
    return mean.to(device, torch.float32), std.to(device, torch.float32)


def normalize_data(feats: torch.Tensor, labels: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
                   dtype: torch.dtype | None = None) -> tuple:
    """
    The probes' input for a batch of segments, raw and z-scored: one row per segment (clip-level), or per frame
    (frame-level).
    Input:
        feats: [B, L, H] or [B, L, T, H]
        labels: [B, ...] or [B, T, ...]
        mean, std: [L, H] from zscore_stats, on the device, float32
        dtype: of x, None = mean's; torch.bfloat16 when the probes train under bf16 autocast, which rounds their
            input to bf16 before the first multiply anyway: the same values, half the memory to copy per probe
    Output:
        x: [2, R, L, H], raw (0) and z-scored (1) features; R = B, or B * T
        y: [R, ...] labels
    """
    f = feats.to(mean.device, mean.dtype, non_blocking=True)
    y = labels.to(mean.device, non_blocking=True)
    if f.dim() == 4:                                                  # [B, L, T, H] -> [B * T, L, H]
        f, y = f.transpose(1, 2).flatten(0, 1), y.flatten(0, 1)
    return torch.stack([f, (f - mean) / std]).to(dtype or mean.dtype), y


class Segments(Dataset):
    """The segments of a disk-backed cache split (frame-level), read by DataLoader workers."""

    def __init__(self, feats: torch.Tensor, labels: torch.Tensor):
        self.feats, self.labels = feats, labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple:
        return self.feats[i].clone(), self.labels[i]


def to_gpu_ahead(chunks: Iterable, device: torch.device) -> Iterator:
    """
    Chunks copied to the GPU one ahead, on their own CUDA stream: the copy of the next chunk overlaps the compute on
    the current one, instead of waiting for it.
    Input:
        chunks: iterable of (feats, labels) in pinned CPU memory (a DataLoader with pin_memory)
        device: a CUDA device
    Output:
        iterator of (feats, labels) on the device, ready for the current stream
    """
    copy_stream, compute_stream = torch.cuda.Stream(device), torch.cuda.current_stream(device)

    def start_copy(chunk):
        if chunk is None:
            return None
        with torch.cuda.stream(copy_stream):
            return [t.to(device, non_blocking=True) for t in chunk]

    chunks = iter(chunks)
    ahead = start_copy(next(chunks, None))
    while ahead is not None:
        compute_stream.wait_stream(copy_stream)          # this chunk's copy finishes before compute reads it
        for t in ahead:
            t.record_stream(compute_stream)              # its memory is reused only after compute is done with it
        current, ahead = ahead, start_copy(next(chunks, None))   # the next copy starts now
        yield tuple(current)


def batches(split: dict, batch_size: int, device: torch.device, order: torch.Tensor | None = None,
            workers: int = 8) -> Iterator:
    """
    Batches of a split's segments.
    Input:
        split: {"feats": [N, ...], "labels": [N, ...]}; feats already on the device (clip-level) or read from disk
               (frame-level)
        batch_size: segments per batch
        device: where the probes are; batches read from disk are copied there, one ahead on a GPU
        order: [N] order of the segments, None = split order
        workers: DataLoader workers reading from disk
    Output:
        iterator of (feats [B, ...], labels [B, ...]) on the device
    """
    feats, labels = split["feats"], split["labels"]
    order = torch.arange(len(labels)) if order is None else order
    if feats.is_cuda:
        return ((feats[i], labels[i]) for i in order.to(feats.device).split(batch_size))
    on_gpu = device.type == "cuda"
    loader = DataLoader(Segments(feats, labels), batch_size=batch_size, sampler=order.tolist(), num_workers=workers,
                        pin_memory=on_gpu)
    return to_gpu_ahead(loader, device) if on_gpu else iter(loader)


def per_probe_loss(loss_cfgs: list[dict], loss_weights: list[float]) -> callable:
    """
    The task's loss for every probe, as MARBLE's probe computes it: each loss averaged over its elements (reduction
    "mean"; over counted targets only, for a loss with an ignored target value), times its weight, summed. With
    several losses (beat tracking: beat, downbeat, tempo), loss k is computed on output k and label k; losses of
    weight 0 are skipped.
    Input:
        loss_cfgs: the config's losses, each {"class_path", "init_args"}
        loss_weights: weight of each loss (MARBLE's loss_weights), e.g. [1.0, 1.0, 0.0]
    Output:
        function (logits [P, R, C], y [R, ...]) -> [P]
    Example:
        GiantSteps: CrossEntropyLoss of logits [P, R, 24] and class indices y [R]
    """
    terms = []
    for k, (cfg, weight) in enumerate(zip(loss_cfgs, loss_weights)):
        if weight == 0:
            continue
        entry = LOSSES[cfg["class_path"]]                                       # KeyError for an unsupported loss
        set_args = {a: v for a, v in cfg.get("init_args", {}).items() if a != "time_dim_mismatch_tol" and v is not None}
        if "as" in entry and set_args:
            raise ValueError(f"{cfg['class_path']} is computed as {entry['as']}; the config also sets {set_args}")
        torch_cfg = copy.deepcopy(entry.get("as", cfg))
        torch_cfg.setdefault("init_args", {})["reduction"] = "none"
        terms.append((k, weight, entry, instantiate_from_config(torch_cfg)))
    several = len(loss_cfgs) > 1

    def loss(logits, y):
        total = 0
        for k, weight, entry, fn in terms:
            out, target = (logits[..., k], y[..., k]) if several else (logits, y)
            counted = target.numel() if "ignore" not in entry else (target != entry["ignore"]).sum().clamp(min=1)
            target = target.expand(len(out), *target.shape)                     # the same labels for every probe
            target = target.to(out.dtype) if entry["float_targets"] else target
            values = fn(out.flatten(0, 1), target.flatten(0, 1)).view(len(out), -1)          # [P, elements]
            total = total + weight * values.sum(dim=1) / counted
        return total
    return loss


def build_probes(settings: list[dict], train_cfg: dict, num_layers: int, in_dim: int, device: torch.device,
                 autocast_dtype: torch.dtype | None) -> StackedProbes:
    """
    StackedProbes of settings with the same hidden layers, freshly initialised.
    Input:
        settings: list of P settings
        train_cfg: from merge_cfg
        num_layers, in_dim: L and H of the cached features
        device: where the probes live
        autocast_dtype: torch.bfloat16 for `precision: bf16` on a GPU, else None
    Output:
        StackedProbes, probe p = settings[p]
    """
    return StackedProbes(
        layer=torch.tensor([-1 if s["layer"] == "weighted_sum" else s["layer"] for s in settings]),
        standardize=torch.tensor([s["standardize"] for s in settings]),
        drop=torch.tensor([s["dropout"] for s in settings]),
        num_layers=num_layers, in_dim=in_dim, hidden_layers=settings[0]["hidden_layers"],
        out_dim=train_cfg["out_dim"], activation=instantiate_from_config({"class_path": train_cfg["activation"]}),
        autocast_dtype=autocast_dtype,
    ).to(device)


def build_probe_group(settings: list[dict], train_cfg: dict, num_layers: int, in_dim: int, device: torch.device,
                      autocast_dtype: torch.dtype | None) -> ProbeGroup:
    """
    The probes of one group of settings (same hidden layers and batch size; see group_batchable_settings), with
    their optimiser, learning-rate schedule and early stopping, ready for stacked.train_stacks.
    Input:
        settings: list of P settings
        train_cfg: from merge_cfg
        num_layers, in_dim: L and H of the cached features
        device: where the probes live
        autocast_dtype: torch.bfloat16 for `precision: bf16` on a GPU, else None
    Output:
        ProbeGroup; optimizer with each probe's learning rate and weight decay
    """
    torch.manual_seed(train_cfg["seed"])                                     # initial weights
    model = build_probes(settings, train_cfg, num_layers, in_dim, device, autocast_dtype)
    per_probe = lambda key: torch.tensor([s[key] for s in settings], dtype=torch.float64, device=device)
    optimizer = StackedAdam(model, lr=per_probe("lr"), weight_decay=per_probe("weight_decay"), **train_cfg["optimizer"])
    return ProbeGroup(model=model, optimizer=optimizer, plateau=StackedPlateau(optimizer, **train_cfg["lr_plateau"]),
                      early_stop=StackedEarlyStop(len(settings), device=device, **train_cfg["early_stopping"]),
                      batch_size=settings[0]["batch_size"])


@torch.no_grad()
def validation_scores(models: list[StackedProbes], val: dict, batch_size: int, normalize: callable,
                      new_monitor: callable) -> list[torch.Tensor]:
    """
    After an epoch: the monitored validation metric of every probe of every model.
    Input:
        models: StackedProbes
        val: the validation split of the cache
        batch_size: segments per batch; for frame-level tasks a multiple of MARBLE's batch size
        normalize: function (feats, labels) -> (x, y), normalize_data with the training mean and std
        new_monitor: function () -> a fresh monitor (scoring.monitor_factory)
    Output:
        list of [P] float64, one per model
    """
    for model in models:
        model.eval()
    monitors = [new_monitor() for _ in models]
    for feats, labels in batches(val, batch_size, next(models[0].parameters()).device):
        x, _ = normalize(feats, labels)
        for model, monitor in zip(models, monitors):
            monitor.update(model(x).float(), labels)
    return [monitor.compute() for monitor in monitors]


@torch.no_grad()
def score_test_split(model: StackedProbes, test: dict, batch_size: int, normalize: callable, task_cfg: dict,
                transform: callable, merger: TrackMerger | None) -> list[dict]:
    """
    Test metrics of every probe of a stack, with the config's own metric classes, as MARBLE's probe tests:
        clip-level tasks: on song logits (mean of each song's segment logits), after the loss's transform;
        frame-level tasks: on every frame; each metric's value on each test batch (BaseTask logs these), averaged
            over batches weighted by batch size; or, for tasks in FRAME_TEST_DECODING (beat tracking), after
            decoding (madmom's DBN), accumulated over the split.
    Input:
        model: StackedProbes of P probes
        test: the test split of the cache
        batch_size: MARBLE's test batch size (the config's data batch_size)
        normalize: function (feats, labels) -> (x, y), normalize_data with the training mean and std
        task_cfg: probe config
        transform: the loss's transform (LOSSES)
        merger: TrackMerger of the test split for clip-level tasks, None for frame-level tasks
    Output:
        list of P dicts {metric name: value}
    """
    model.eval()
    metric_cfgs, num_probes = task_cfg["model"]["init_args"]["metrics"]["test"], len(model.layer)
    device = next(model.parameters()).device
    if merger is not None:
        logits = torch.cat([model(normalize(f, y)[0]).float() for f, y in batches(test, batch_size, device)], dim=1)
        preds = transform(merger.merge(logits))
        return [{name: metric_score(cfg, preds[p], merger.labels) for name, cfg in metric_cfgs.items()}
                for p in range(num_probes)]
    decode, names = FRAME_TEST_DECODING.get(task_cfg["model"]["class_path"], (None, metric_cfgs))
    metrics = [{name: instantiate_from_config(metric_cfgs[name]) for name in names} for _ in range(num_probes)]
    batch_means = [dict.fromkeys(names, 0.0) for _ in range(num_probes)]
    segments = len(test["labels"])
    for feats, labels in batches(test, batch_size, device):
        x, _ = normalize(feats, labels)
        logits = model(x).float().view(num_probes, *labels.shape[:2], -1).cpu()             # [P, B, T, C]
        labels = labels.cpu()                                         # the test metrics run on the CPU, as MARBLE's
        for p in range(num_probes):
            for name, metric in metrics[p].items():
                if decode is None:
                    batch_means[p][name] += float(metric(transform(logits[p]), labels)) * len(labels) / segments
                else:
                    metric.update(*decode(name, logits[p], labels, task_cfg["model"]["init_args"]))
    if decode is None:
        return batch_means
    return [{name: float(metric.compute()) for name, metric in probe.items()} for probe in metrics]


def load_probes(picks: list[tuple[int, str]], settings: list[dict], where: dict, records: list[dict],
                build: callable) -> StackedProbes:
    """
    One StackedProbes holding saved weights of chosen probes, all with the same hidden layers.
    Input:
        picks: list of (setting index, "best_params" or "last_params")
        settings: all settings
        where: {setting index: (stack, row in the stack)}
        records: train_stacks' results, one per stack
        build: function (settings) -> StackedProbes, see build_probes
    Output:
        StackedProbes, probe p = picks[p]'s weights
    """
    model = build([settings[i] for i, _ in picks])
    for name, param in model.named_parameters():
        param.data.copy_(torch.stack([records[where[i][0]][weights][name][where[i][1]] for i, weights in picks]))
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid-search MARBLE probes on cached features.")
    parser.add_argument("-c", "--config", required=True, help="MARBLE probe config the features were extracted with")
    parser.add_argument("--grid", required=True, help="grid file, e.g. configs/grid_search/jukemir.yaml")
    parser.add_argument("--cache_dir", required=True, help="feature cache written by marble.grid_search.extract")
    parser.add_argument("--out", required=True, help="output folder; must not exist yet")
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} exists; never overwrite results")

    # 1. Load configs
    task_cfg, grid_search_cfg = load_yaml(args.config), load_yaml(args.grid)
    train_cfg = merge_cfg(grid_search_cfg, task_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_dtype = torch.bfloat16 if train_cfg["precision"].startswith("bf16") and device.type == "cuda" else None
    model_args = task_cfg["model"]["init_args"]
    # MARBLE computes per-segment and per-frame metrics on batches of this size; R2 and chord accuracy depend on it
    marble_batch_size = task_cfg["data"]["init_args"]["batch_size"]

    # 2. Data, loss and monitored metric
    cache = {s: load_split(args.cache_dir, s) for s in SPLITS}
    per_frame_task = cache["train"]["feats"].dim() == 4                      # [N, L, T, H], read from disk
    if not per_frame_task:                                                    # small: keep on the GPU
        for split in cache.values():
            split.update({k: v.to(device) for k, v in split.items() if torch.is_tensor(v)})
    mean, std = zscore_stats(cache["train"], per_frame_task, device)
    normalize = partial(normalize_data, mean=mean, std=std, dtype=autocast_dtype)
    losses = model_args["losses"]
    loss_fn = per_probe_loss(losses, model_args.get("loss_weights", [1.0] * len(losses)))
    transform = LOSSES[losses[0]["class_path"]]["transform"]              # applied before metrics: sigmoid / identity
    per_song = task_cfg["model"]["class_path"] in VALIDATE_PER_SONG
    val_keys = cache["val"]["keys"] if per_song else range(len(cache["val"]["keys"]))   # a key per segment: no merging
    monitor = train_cfg["monitor_metric"]
    new_monitor = monitor_factory(monitor, model_args["metrics"]["val"][monitor], transform,
                                  TrackMerger(val_keys, cache["val"]["labels"]).to(device),
                                  None if per_song else marble_batch_size)

    # 3. Expand the grid into probe settings, and group them into stacks
    num_layers, in_dim = cache["train"]["feats"].shape[1], cache["train"]["feats"].shape[-1]
    settings = get_all_probe_settings(grid_search_cfg["grid"], num_layers=num_layers)
    groups = group_batchable_settings(settings, train_cfg["frame_probes_per_stack"] if per_frame_task else None)
    micro_batch_size = train_cfg["frame_micro_batch_size"] if per_frame_task else None   # segments per read: memory
    val_batch_size = micro_batch_size or max(s["batch_size"] for s in settings)   # segments per validation read
    if per_frame_task and val_batch_size % marble_batch_size:  # frame-level monitors score MARBLE's batches
        raise ValueError(f"frame_micro_batch_size {val_batch_size} must be a multiple of MARBLE's {marble_batch_size}")

    # 4. Train every stack, reading the training data once per epoch for all of them
    start = time.time()
    stacks = [build_probe_group([settings[i] for i in idx], train_cfg, num_layers, in_dim, device, autocast_dtype)
              for idx in groups]
    shuffle = torch.Generator().manual_seed(train_cfg["seed"])
    records = train_stacks(
        stacks,
        epoch_batches=lambda size: batches(cache["train"], size, device,
                                           torch.randperm(len(cache["train"]["labels"]), generator=shuffle)),
        normalize=normalize, loss_fn=loss_fn,
        evaluate=lambda models: validation_scores(models, cache["val"], val_batch_size, normalize, new_monitor),
        max_epochs=train_cfg["max_epochs"], micro_batch_size=micro_batch_size)
    seconds = round(time.time() - start, 1)
    # Gather each stack's rows into one tensor per result, in settings order: row i = settings[i]
    results, where = {}, {}
    for k, (idx, record) in enumerate(zip(groups, records)):
        where.update({i: (k, j) for j, i in enumerate(idx)})
        for key, value in record.items():
            if not key.endswith("_params"):
                results.setdefault(key, torch.empty(len(settings), *value.shape[1:], dtype=value.dtype))[idx] = value.cpu()
    timing = [{"hidden_layers": list(settings[idx[0]]["hidden_layers"]), "batch_size": settings[idx[0]]["batch_size"],
               "probes": len(idx), "epochs": int(record["epochs"].max())} for idx, record in zip(groups, records)]
    print(f"{len(stacks)} stacks, {len(settings)} probes: {seconds} s", flush=True)

    # 5. Select on validation only, under two protocols; test scores only for the selected probes
    #    best_epoch: each probe at its best validation epoch (standard checkpointing)
    #    last_epoch: each probe at its last epoch (MARBLE loads its latest checkpoint)
    protocols = {"best_epoch": ("best_val", "best_params"), "last_epoch": ("last_val", "last_params")}
    candidates = {"all": list(range(len(settings)))}                    # then the settings of each layer
    for i, s in enumerate(settings):
        candidates.setdefault(f"layer_{s['layer']}", []).append(i)
    chosen = {}                                                         # protocol -> {candidate: setting index}
    for protocol, (score_key, _) in protocols.items():
        val_scores = results[score_key].nan_to_num(nan=-math.inf)       # [S]; a diverged probe never wins
        chosen[protocol] = {name: idx[int(val_scores[idx].argmax())] for name, idx in candidates.items()}  # ties: first
    picks = sorted({(i, protocols[protocol][1]) for protocol in chosen for i in chosen[protocol].values()})
    build = lambda chosen_settings: build_probes(chosen_settings, train_cfg, num_layers, in_dim, device, autocast_dtype)
    test = {}                                                           # (setting index, weights) -> test metrics
    for hidden in {settings[i]["hidden_layers"] for i, _ in picks}:
        same = [pick for pick in picks if settings[pick[0]]["hidden_layers"] == hidden]
        model = load_probes(same, settings, where, records, build)
        merger = None if per_frame_task else TrackMerger(cache["test"]["keys"], cache["test"]["labels"]).to(device)
        scores = score_test_split(model, cache["test"], marble_batch_size, normalize, task_cfg, transform, merger)
        test.update(zip(same, scores))
    validation_summaries = [validation_summary(s, results, i) for i, s in enumerate(settings)]
    winners = {protocol: {name: {**validation_summaries[i], "test": test[(i, protocols[protocol][1])]}
                          for name, i in chosen[protocol].items()}
               for protocol in protocols}
    for protocol, best in ((p, w["all"]) for p, w in winners.items()):
        print(f"{protocol}: {best['describe']}  val {best['val'][protocol]:.4f}  test {best['test']}")

    # 6. Write results.json and every probe's validation curves (curves.pt)
    out.mkdir(parents=True)
    validation = "frame" if per_frame_task else "song (mean segment logits)" if per_song else "segment"
    report = {
        "config": args.config, "grid": args.grid, "cache_dir": args.cache_dir,
        "cache_meta": json.loads((Path(args.cache_dir) / "meta.json").read_text()),
        "marble": git_state(), "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "selection": f"{train_cfg['monitor']} per validation {validation} (as MARBLE); best_epoch: each probe tested "
                     "at its best validation epoch, last_epoch: at its last epoch (as MARBLE)",
        "train_cfg": train_cfg, "seconds": seconds, "stacks": timing, "winners": winners,
        "probes": validation_summaries,
    }
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save({"settings": settings, "val_curve": results["val_curve"]}, out / "curves.pt")


if __name__ == "__main__":
    main()
