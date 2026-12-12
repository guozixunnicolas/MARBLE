"""
Grid-search MARBLE probes on cached features (see extract.py): every setting of a grid file, on every encoder
layer and on MARBLE's learned layer weighted sum, trained in a few stacks at once (see stacked.py).

The probe config supplies only what defines the task: number of classes, loss, metrics and the monitored
validation metric. How probes are trained (the grid, and seed, precision, epochs, activation, Adam, early stopping
and ReduceLROnPlateau) comes from the grid file and is the same for every task and encoder. Validation scores
per segment or per song as the task's MARBLE probe does (VALIDATE_PER_SONG); test scores per song (the mean of
each song's segment logits).
Each probe is tested at its last epoch, as in MARBLE, and also at its best validation epoch.

Selection uses validation only. Test scores are computed only for the selected probes: the best overall, the
best learned weighted sum and the best probe of each layer.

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

import torch

from marble.core.utils import instantiate_from_config
from marble.grid_search.extract import SPLITS, git_state
from marble.grid_search.utils import (get_all_probe_settings, group_batchable_settings, load_yaml, merge_cfg,
                                      validation_summary)
from marble.grid_search.scoring import LOSSES, VALIDATE_PER_SONG, TrackMerger, metric_score, monitor_scorer
from marble.grid_search.stacked import (StackedAdam, StackedEarlyStop, StackedPlateau, StackedProbes, predict,
                                        train_stack)


def get_parallel_standardized_data(cache: dict, device: torch.device) -> dict:
    """
    Every probe can use raw and standardized data, stacked so that probes trained in parallel each pick
    their own form by index.
    Input:
        cache: {split: {"feats": [N, L, H], ...}} from extract.py
        device: where to put the result
    Output:
        {split: [2, N, L, H] float32}: [0] raw, [1] standardized
    Example:
        GiantSteps, our encoder: {"train": [2, 3687, 25, 384], "val": [2, 942, 25, 384], "test": [2, 2406, 25, 384]}
    """
    train = cache["train"]["feats"].double()
    mean, std = train.mean(dim=0), train.std(dim=0, unbiased=False)
    std[std < 10 * torch.finfo(torch.float64).eps] = 1.0                   # StandardScaler's zero-variance rule
    return {s: torch.stack([cache[s]["feats"], ((cache[s]["feats"].double() - mean) / std).float()]).to(device)
            for s in SPLITS}


def per_probe_loss(loss_cfg: dict, float_targets: bool) -> callable:
    """
    The task's loss, averaged over all its elements per probe (= the loss's reduction "mean").
    Input:
        loss_cfg: {"class_path", "init_args"} of the task's loss
        float_targets: cast targets to the logits' dtype (LOSSES), as MARBLE's multi-label probe does
            (`y.to(logits.dtype)`); False keeps class indices
    Output:
        P: the number of probes
        B: the batch size
        C: the number of classes, tags or regression outputs
        function (logits [P, B, C], y [P, B] classes or [P, B, C] tags / targets) -> [P]
    """
    loss_cfg = copy.deepcopy(loss_cfg)
    loss_cfg.setdefault("init_args", {})["reduction"] = "none"
    fn = instantiate_from_config(loss_cfg)

    def loss(logits, y):
        n_probes, b = logits.shape[:2]
        logits = logits.reshape(n_probes * b, *logits.shape[2:])
        y = y.reshape(n_probes * b, *y.shape[2:])
        y = y.to(logits.dtype) if float_targets else y
        return fn(logits, y).view(n_probes, -1).mean(dim=1)
    return loss


def build_grouped_probes(settings: list[dict], train_cfg: dict, num_layers: int, in_dim: int, device: torch.device,
                         autocast_dtype: torch.dtype | None
                         ) -> tuple[StackedProbes, StackedAdam, StackedPlateau, StackedEarlyStop]:
    """
    Build the probes of one group of settings (same hidden layers and batch size; see group_batchable_settings),
    with their optimiser, learning-rate schedule and early stopping, ready for stacked.train_stack.
    Input:
        settings: list of P settings
        train_cfg: from merge_cfg
        num_layers, in_dim: L and H of the cached features
        device: where the probes live
        autocast_dtype: torch.bfloat16 for `precision: bf16` on a GPU, else None
    Output:
        model: StackedProbes, probe p = settings[p]
        optimizer: StackedAdam with each probe's learning rate and weight decay
        plateau: StackedPlateau, the learning-rate drops
        early_stop: StackedEarlyStop
    """
    torch.manual_seed(train_cfg["seed"])        # initial weights (and the shuffles of the training that follows)
    activation = instantiate_from_config({"class_path": train_cfg["activation"]})

    def get_settings_from_probes_by_settings(key: str, dtype: torch.dtype) -> torch.Tensor:
        """
        Convert "per probe, all settings" (the list of setting dicts) into "per setting, all probes" (a tensor).
        Input:
            key: a setting key, e.g. "lr"
            dtype: dtype of the result
        Output:
            [P] tensor on device; entry p = settings[p][key]
        Example:
            key "lr", 3 probes with lr 1e-5, 1e-4, 1e-3 -> tensor([1e-5, 1e-4, 1e-3])
        """
        return torch.tensor([s[key] for s in settings], dtype=dtype, device=device)

    model = StackedProbes(
        layer=torch.tensor([-1 if s["layer"] == "weighted_sum" else s["layer"] for s in settings]),
        standardize=torch.tensor([s["standardize"] for s in settings]),
        drop=torch.tensor([s["dropout"] for s in settings]),
        num_layers=num_layers, in_dim=in_dim, hidden_layers=settings[0]["hidden_layers"],
        out_dim=train_cfg["out_dim"], activation=activation, autocast_dtype=autocast_dtype,
    ).to(device)
    optimizer = StackedAdam(model, lr=get_settings_from_probes_by_settings("lr", torch.float64),
                            weight_decay=get_settings_from_probes_by_settings("weight_decay", torch.float64),
                            **train_cfg["optimizer"])
    plateau = StackedPlateau(optimizer, **train_cfg["lr_plateau"])
    early_stop = StackedEarlyStop(len(settings), device=device, **train_cfg["early_stopping"])
    return model, optimizer, plateau, early_stop


def evaluate_all_probes(model: StackedProbes, data: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """
    After an epoch: every probe's validation score, and its test track logits.
    Input:
        model: StackedProbes of P probes
        data: from main(): input, validation_merger, test_merger, output_transform, monitor_scorer
    Output:
        val: [P] float64, the monitored metric per validation segment or song (see VALIDATE_PER_SONG)
        test: [P, T, C] test track logits (mean of clip logits)
    """
    val_logits = data["validation_merger"].merge(predict(model, data["input"]["val"]))  # [P, segments or songs, C]
    val = data["monitor_scorer"](data["output_transform"](val_logits), data["validation_merger"].labels)
    test = data["test_merger"].merge(predict(model, data["input"]["test"]))
    return val, test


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

    # 2. Static input for each probe
    cache = {s: torch.load(Path(args.cache_dir) / f"{s}.pt") for s in SPLITS}
    (loss_cfg,) = task_cfg["model"]["init_args"]["losses"]   # e.g. torch.nn.CrossEntropyLoss
    loss_info = LOSSES[loss_cfg["class_path"]]               # e.g. {"float_targets": True, "transform": torch.sigmoid}
    per_song = task_cfg["model"]["class_path"] in VALIDATE_PER_SONG
    val_keys = cache["val"]["keys"] if per_song else range(len(cache["val"]["keys"]))   # a key per segment: no merging
    data = {
        "input": get_parallel_standardized_data(cache, device),
        "label": cache["train"]["labels"].to(device),
        "validation_merger": TrackMerger(val_keys, cache["val"]["labels"]).to(device), #TODO: need better naming in cache
        "test_merger": TrackMerger(cache["test"]["keys"], cache["test"]["labels"]).to(device), #TODO: need better naming in cache
        "output_transform": loss_info["transform"],           # applied before metrics: sigmoid / identity
        "monitor_scorer": monitor_scorer(task_cfg["model"]["init_args"]["metrics"]["val"][train_cfg["monitor_metric"]]), #TODO: Each epoch, every probe needs a validation score: it drives early stopping, the learning-rate drops and best-epoch tracking.
        "loss_all_probes": per_probe_loss(loss_cfg, loss_info["float_targets"]),
    }

    # 3. Expand the grid into probe settings
    settings = get_all_probe_settings(grid_search_cfg["grid"], num_layers=cache["train"]["feats"].shape[1])

    # 4. Train each group of settings (same hidden layers and batch size) in one go
    _, _, num_layers, in_dim = data["input"]["train"].shape
    evaluate = partial(evaluate_all_probes, data=data)
    results, timing = {}, []
    for (hidden_layer, batch_size), setting_indices in group_batchable_settings(settings).items():
        start = time.time()
        model, optimizer, plateau, early_stop = build_grouped_probes(
            [settings[i] for i in setting_indices], train_cfg, num_layers, in_dim, device, autocast_dtype)
        group_results = train_stack(model, optimizer, plateau, early_stop, data["input"]["train"], data["label"],
                                    data["loss_all_probes"], evaluate, batch_size=batch_size,
                                    max_epochs=train_cfg["max_epochs"])
        # Gather each group's rows into one tensor per result, in settings order: row i = settings[i]
        for key, value in group_results.items():
            if key not in results:                                     # first group: one empty row per setting
                results[key] = torch.empty(len(settings), *value.shape[1:], dtype=value.dtype)
            results[key][setting_indices] = value.cpu()               # row j of the group -> setting_indices[j]
        timing.append({"hidden_layers": list(hidden_layer), "batch_size": batch_size, "probes": len(setting_indices),
                       "epochs": int(group_results["epochs"].max()), "seconds": round(time.time() - start, 1)})
        print(f"stack hidden {list(hidden_layer)} batch {batch_size}: {timing[-1]}", flush=True)

    # 5. Select on validation only, under two protocols; test scores only for the selected probes
    #    best_epoch: each probe is tested at its best validation epoch (standard checkpointing)
    #    last_epoch: each probe is tested at its last epoch (MARBLE loads its latest checkpoint)
    validation_summaries = [validation_summary(s, results, i) for i, s in enumerate(settings)]
    candidates = {"all": list(range(len(settings)))}                    # then the settings of each layer
    for i, s in enumerate(settings):
        candidates.setdefault(f"layer_{s['layer']}", []).append(i)
    test_metrics, test_labels = task_cfg["model"]["init_args"]["metrics"]["test"], data["test_merger"].labels

    # protocol -> (validation score it ranks by, test logits it is scored with)
    protocols = {"best_epoch": ("best_val", "best_test_logits"),       # weights at the best validation epoch
                 "last_epoch": ("last_val", "last_test_logits")}       # weights at the last epoch (as MARBLE)

    def test_scores(i: int) -> dict:
        """Probe i's test metrics under each protocol."""
        return {protocol: {m: metric_score(mcfg, data["output_transform"](results[logits_key][i]), test_labels)
                           for m, mcfg in test_metrics.items()}
                for protocol, (_, logits_key) in protocols.items()}

    winners = {}
    # picks a winner from every candidate set and attaches that winner's test scores
    for protocol, (score_key, _) in protocols.items():
        val_scores = results[score_key].nan_to_num(nan=-math.inf)       # [S]; a diverged probe never wins
        winners[protocol] = {}
        for name, idx in candidates.items():
            i = idx[int(val_scores[idx].argmax())] #find the validation score, select the largest, map to the setting's index
            winners[protocol][name] = {**validation_summaries[i], "test": test_scores(i)}
        best = winners[protocol]["all"]
        print(f"{protocol}: {best['describe']}  val {best['val'][protocol]:.4f}  test {best['test'][protocol]}")

    # 6. Write results.json and every probe's validation curves (curves.pt)
    out.mkdir(parents=True)
    report = {
        "config": args.config, "grid": args.grid, "cache_dir": args.cache_dir,
        "cache_meta": json.loads((Path(args.cache_dir) / "meta.json").read_text()),
        "marble": git_state(), "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "selection": f"{train_cfg['monitor']} per validation {'song (mean segment logits)' if per_song else 'segment'} "
                     "(as MARBLE); best_epoch: each probe tested at its best validation epoch, last_epoch: at its "
                     "last epoch (as MARBLE)",
        "train_cfg": train_cfg, "stacks": timing, "winners": winners,
        "probes": validation_summaries,
    }
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save({"settings": settings, "val_curve": results["val_curve"]}, out / "curves.pt")


if __name__ == "__main__": 
    main()
