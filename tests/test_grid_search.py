"""
Tests for marble.grid_search:
    - a stack of probes trains exactly like MARBLE's own modules (LayerSelector / LayerWeightedSum, TimeAvgPool,
      MLPDecoder) trained one by one with torch Adam;
    - train_stack (epochs, shuffles, plateau, early stopping, best and last epoch) matches the same probes trained
      one at a time with torch Adam, ReduceLROnPlateau and Lightning EarlyStopping;
    - per-probe dropout, ReduceLROnPlateau and EarlyStopping behave like nn.Dropout, torch and Lightning;
    - lookup-table scores equal the GiantSteps config's metrics, and the table refuses metrics it cannot represent;
    - track merging, grid expansion and an end-to-end run on synthetic features.
Run with pytest, or without it from the MARBLE root: PYTHONPATH=. python tests/test_grid_search.py
"""
import inspect
import json
import math
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
import yaml
from lightning.pytorch.callbacks import EarlyStopping

from marble.grid_search.utils import get_all_probe_settings, group_batchable_settings, load_yaml, merge_cfg
from marble.grid_search.scoring import TrackMerger, metric_score, score_table, table_score
from marble.grid_search.stacked import (StackedAdam, StackedEarlyStop, StackedPlateau, StackedProbes, dropout, predict,
                                        train_stack)
from marble.modules.decoders import MLPDecoder
from marble.modules.transforms import LayerSelector, LayerWeightedSum, TimeAvgPool

ROOT = Path(__file__).resolve().parents[1]
GS_CONFIG = ROOT / "configs/probe.MERT-v1-95M.GS.yaml"
GRID = ROOT / "configs/grid_search/jukemir.yaml"


def _marble_probe(layer: int, num_layers: int, in_dim: int, hidden: list, out_dim: int) -> torch.nn.ModuleList:
    """MARBLE's own probe head for one setting (dropout 0, so its training is deterministic)."""
    head = LayerWeightedSum(num_layers) if layer < 0 else LayerSelector([layer])
    decoder = MLPDecoder(in_dim=in_dim, out_dim=out_dim, hidden_layers=hidden,
                         activation_fn={"class_path": "torch.nn.ReLU"}, dropout=0.0)
    return torch.nn.ModuleList([head, TimeAvgPool(), decoder])


def _marble_forward(probe: torch.nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    """x: [B, L, H] time-averaged features -> logits, through MARBLE's modules (each layer as a [B, 1, H] state)."""
    hidden_states = tuple(x[:, l:l + 1, :] for l in range(x.shape[1]))
    return probe[2](probe[1](probe[0](hidden_states)))


def _marble_copy(model: StackedProbes, p: int, layer: torch.Tensor, num_layers: int, in_dim: int, hidden: list,
                 out_dim: int) -> torch.nn.ModuleList:
    """MARBLE's modules for probe p of a stack, holding the stack's current weights of that probe."""
    probe = _marble_probe(int(layer[p]), num_layers, in_dim, hidden, out_dim)
    linears = [m for m in probe[2].net if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for lin, w, b in zip(linears, model.weights, model.biases):
            lin.weight.copy_(w[p].T)
            lin.bias.copy_(b[p, 0])
        if layer[p] < 0:
            probe[0].conv.weight.copy_(model.mix_weight[p].view(1, -1, 1))
            probe[0].conv.bias.copy_(model.mix_bias[p:p + 1])
    return probe


def _check_stack_matches_marble(hidden: list) -> None:
    torch.manual_seed(0)
    n, num_layers, in_dim, out_dim, batch, steps = 40, 4, 6, 5, 8, 25
    feats = torch.randn(n, num_layers, in_dim)
    x = torch.stack([feats, (feats - feats.mean(0)) / feats.std(0, unbiased=False)])
    y = torch.randint(out_dim, (n,))
    layer = torch.tensor([0, 3, -1, -1])
    standardize = torch.tensor([False, True, False, True])
    lr = torch.tensor([1e-2, 1e-3, 3e-3, 1e-2], dtype=torch.float64)
    wd = torch.tensor([0.0, 1e-3, 1e-4, 1e-2], dtype=torch.float64)
    model = StackedProbes(layer, standardize, torch.zeros(4), num_layers, in_dim, tuple(hidden), out_dim,
                          torch.nn.ReLU())
    opt = StackedAdam(model, lr.clone(), wd)

    probes = [_marble_copy(model, p, layer, num_layers, in_dim, hidden, out_dim) for p in range(4)]
    optims = [torch.optim.Adam(probes[p].parameters(), lr=float(lr[p]), weight_decay=float(wd[p])) for p in range(4)]

    gen = torch.Generator().manual_seed(1)
    active = torch.ones(4, dtype=torch.bool)
    for _ in range(steps):
        idx = torch.randint(n, (4, batch), generator=gen)
        model.train()
        logits = model(x, idx)
        loss = F.cross_entropy(logits.reshape(-1, out_dim), y[idx].reshape(-1), reduction="none").view(4, -1).mean(1)
        model.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step(active)
        for p in range(4):
            out = _marble_forward(probes[p], x[int(standardize[p]), idx[p]])
            optims[p].zero_grad()
            F.cross_entropy(out, y[idx[p]]).backward()
            optims[p].step()

    model.eval()
    stacked = predict(model, x)
    for p in range(4):
        with torch.no_grad():
            separate = _marble_forward(probes[p], x[int(standardize[p])])
        assert torch.allclose(stacked[p], separate, atol=1e-10), (hidden, p, (stacked[p] - separate).abs().max())

    # An inactive probe keeps its parameters.
    before = [w.detach().clone() for w in model.weights]
    model.train()
    idx = torch.randint(n, (4, batch), generator=gen)
    loss = F.cross_entropy(model(x, idx).reshape(-1, out_dim), y[idx].reshape(-1))
    model.zero_grad(set_to_none=True)
    loss.backward()
    opt.step(torch.tensor([False, True, True, True]))
    assert all(torch.equal(w[0], b[0]) for w, b in zip(model.weights, before))
    assert not all(torch.equal(w[1], b[1]) for w, b in zip(model.weights, before))


def test_stack_matches_marble_modules() -> None:
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)                    # exact comparison
    try:
        _check_stack_matches_marble(hidden=[])                # linear probe
        _check_stack_matches_marble(hidden=[7])               # MLP probe
    finally:
        torch.set_default_dtype(default)


def _check_train_stack_matches_serial(hidden: list) -> float:
    """
    Train 6 probes with train_stack, and the same 6 one at a time (MARBLE's modules, torch Adam and
    ReduceLROnPlateau, Lightning EarlyStopping) on the same shuffles; compare every result train_stack returns.
    float32, as in real runs: values agree up to rounding, decisions (epochs, stopping, best epoch) exactly.
    Output:
        the largest difference between the two, over all compared values
    """
    torch.manual_seed(0)
    num_layers, in_dim, out_dim, batch, max_epochs, tol = 4, 6, 5, 10, 15, 1e-4
    n_train, n_val, n_test = 48, 30, 20                            # 48 = 4 batches of 10 + a short batch of 8
    feats = torch.randn(n_train + n_val + n_test, num_layers, in_dim)
    labels = (feats[:, 1] @ torch.randn(in_dim, out_dim)).argmax(-1)          # learnable from layer 1 ...
    noisy = torch.rand(len(labels)) < 0.2
    labels[noisy] = torch.randint(out_dim, (int(noisy.sum()),))               # ... with 20% label noise
    mean, std = feats[:n_train].mean(0), feats[:n_train].std(0, unbiased=False)
    x_all = torch.stack([feats, (feats - mean) / std])                         # [2, N, L, H]: raw, z-scored
    x, x_val, x_test = x_all[:, :n_train], x_all[:, n_train:n_train + n_val], x_all[:, n_train + n_val:]
    y, y_val = labels[:n_train], labels[n_train:n_train + n_val]
    layer = torch.tensor([0, 1, -1, 3, -1, 1])
    standardize = torch.tensor([False, True, False, True, True, False])
    lr = torch.tensor([3e-2, 1e-2, 3e-2, 3e-3, 1e-2, 1e-1], dtype=torch.float64)
    wd = torch.tensor([0.0, 1e-3, 1e-2, 0.0, 1e-4, 1e-3], dtype=torch.float64)
    n_probes = len(layer)
    plateau_kwargs = dict(factor=0.5, patience=1, threshold=1e-4, threshold_mode="rel", cooldown=0, min_lr=0.0,
                          eps=1e-8)
    es_patience = 3

    model = StackedProbes(layer, standardize, torch.zeros(n_probes), num_layers, in_dim, tuple(hidden), out_dim,
                          torch.nn.ReLU())
    serial = [_marble_copy(model, p, layer, num_layers, in_dim, hidden, out_dim) for p in range(n_probes)]
    opt = StackedAdam(model, lr.clone(), wd)
    plateau = StackedPlateau(opt, **plateau_kwargs)
    stop = StackedEarlyStop(n_probes, patience=es_patience, min_delta=0.0, device=torch.device("cpu"))

    def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none").view(target.shape).mean(1)

    def evaluate(m: StackedProbes) -> tuple:
        val = -F.cross_entropy(predict(m, x_val).flatten(0, 1), y_val.repeat(n_probes), reduction="none")
        return val.view(n_probes, -1).mean(1).double(), predict(m, x_test)

    orders, real_rand = [], torch.rand
    def recording_rand(*args, **kwargs):                       # train_stack's only random draw: each epoch's shuffle
        out = real_rand(*args, **kwargs)
        orders.append(out.argsort(dim=1))
        return out
    with mock.patch.object(torch, "rand", recording_rand):
        stacked = train_stack(model, opt, plateau, stop, x, y, loss_fn, evaluate, batch_size=batch,
                              max_epochs=max_epochs)

    def train_serial(p: int) -> dict:
        """Probe p alone, on the shuffles train_stack drew for it."""
        probe, s = serial[p], int(standardize[p])
        opt_p = torch.optim.Adam(probe.parameters(), lr=float(lr[p]), weight_decay=float(wd[p]))
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_p, mode="max", **plateau_kwargs)
        es = EarlyStopping(monitor="val", mode="max", patience=es_patience)
        out = {"val_curve": [], "best_val": -math.inf, "stopped": False}
        for epoch, order in enumerate(orders):
            probe.train()
            for start in range(0, n_train, batch):
                idx = order[p, start:start + batch]
                loss = F.cross_entropy(_marble_forward(probe, x[s, idx]), y[idx])
                opt_p.zero_grad()
                loss.backward()
                opt_p.step()
            probe.eval()
            with torch.no_grad():
                val = -F.cross_entropy(_marble_forward(probe, x_val[s]), y_val).double()
                test = _marble_forward(probe, x_test[s])
            out["val_curve"].append(float(val))
            if val > out["best_val"]:
                out.update(best_val=float(val), best_epoch=epoch, best_test_logits=test)
            sched.step(float(val))
            if es._evaluate_stopping_criteria(val)[0]:
                out["stopped"] = True
                break
        out.update(epochs=epoch + 1, last_val=float(val), last_test_logits=test)
        return out

    max_diff = 0.0
    for p in range(n_probes):
        ref = train_serial(p)
        n_ep = ref["epochs"]
        assert (int(stacked["epochs"][p]), bool(stacked["stopped"][p]), int(stacked["best_epoch"][p])) == \
            (n_ep, ref["stopped"], ref["best_epoch"]), (hidden, p)
        assert stacked["val_curve"][p, n_ep:].isnan().all(), (hidden, p)
        pairs = [(stacked["val_curve"][p, :n_ep], torch.tensor(ref["val_curve"], dtype=torch.float64)),
                 (stacked["best_val"][p], torch.tensor(ref["best_val"], dtype=torch.float64)),
                 (stacked["last_val"][p], torch.tensor(ref["last_val"], dtype=torch.float64)),
                 (stacked["best_test_logits"][p], ref["best_test_logits"]),
                 (stacked["last_test_logits"][p], ref["last_test_logits"])]
        diff = max(float((a - b).abs().max()) for a, b in pairs)
        assert diff < tol, (hidden, p, diff)
        max_diff = max(max_diff, diff)
    # The test exercised both ways a probe ends, so "best" and "last" differ for some probes
    assert stacked["stopped"].any() and not stacked["stopped"].all(), stacked["stopped"]
    return max_diff


def test_train_stack_matches_serial() -> None:
    for hidden in ([], [7]):                                  # linear and MLP probes
        print(f"train_stack vs serial, hidden {hidden}: max difference {_check_train_stack_matches_serial(hidden):.1e}")


def test_dropout_rate_and_scale() -> None:
    torch.manual_seed(0)
    x = torch.ones(3, 2000, 100)
    p = torch.tensor([0.0, 0.25, 0.75]).view(3, 1, 1)
    out = dropout(x, p)
    zero = (out == 0).float().mean(dim=(1, 2))
    assert torch.allclose(zero, p.view(3), atol=0.01), zero
    for i in range(3):
        kept = out[i][out[i] != 0]
        assert torch.allclose(kept, torch.full_like(kept, 1 / (1 - p[i].item())))


def test_plateau_matches_torch() -> None:
    torch.manual_seed(0)
    lrs = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    scores = torch.randint(0, 4, (60, len(lrs))).double() / 4             # many ties and plateaus
    for mode in ("rel", "abs"):
        kwargs = dict(factor=0.1, patience=2, threshold=0.1 if mode == "abs" else 1e-4, threshold_mode=mode,
                      cooldown=1, min_lr=1e-8, eps=1e-8)
        ours = StackedPlateau(types.SimpleNamespace(lr=torch.tensor(lrs, dtype=torch.float64)), **kwargs)
        theirs = []
        for lr in lrs:
            opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=lr)
            theirs.append((opt, torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", **kwargs)))
        for row in scores:
            ours.step(row)
            for (opt, sched), s in zip(theirs, row.tolist()):
                sched.step(s)
            expected = torch.tensor([opt.param_groups[0]["lr"] for opt, _ in theirs], dtype=torch.float64)
            assert torch.equal(ours.opt.lr, expected), (mode, ours.opt.lr, expected)


def test_early_stop_matches_lightning() -> None:
    torch.manual_seed(0)
    scores = torch.randint(0, 5, (40, 6)).double() / 10
    scores[7, 5] = math.nan
    ours = StackedEarlyStop(6, patience=3, min_delta=0.05, device=torch.device("cpu"))
    first_ours = [None] * 6
    for epoch, row in enumerate(scores):
        active = ours.step(row)
        for p in range(6):
            if not active[p] and first_ours[p] is None:
                first_ours[p] = epoch
    for p in range(6):
        es = EarlyStopping(monitor="x", mode="max", patience=3, min_delta=0.05)
        first = next((e for e, s in enumerate(scores[:, p]) if es._evaluate_stopping_criteria(s.float())[0]), None)
        assert first == first_ours[p], (p, first, first_ours[p])


def test_score_table_matches_gs_metrics() -> None:
    metrics = load_yaml(GS_CONFIG)["model"]["init_args"]["metrics"]["test"]
    gen = torch.Generator().manual_seed(0)
    logits, labels = torch.randn(500, 24, generator=gen), torch.randint(24, (500,), generator=gen)
    for name, cfg in metrics.items():
        table = score_table(cfg, 24)
        ours = table_score(table, logits.argmax(-1)[None], labels).item()
        assert math.isclose(ours, metric_score(cfg, logits, labels), abs_tol=1e-9), name
    macro_f1 = {"class_path": "torchmetrics.F1Score", "init_args": {"task": "multiclass", "num_classes": 24,
                                                                     "average": "macro"}}
    try:
        score_table(macro_f1, 24)
    except ValueError:
        pass
    else:
        raise AssertionError("macro F1 is not a per-item mean; score_table must refuse it")


def test_track_merger() -> None:
    keys = ["b", "a", "b", "c", "a"]
    labels = torch.tensor([1, 0, 1, 2, 0])
    merger = TrackMerger(keys, labels)
    logits = torch.randn(2, 5, 3)
    merged = merger.merge(logits)                                  # tracks in sorted order: a, b, c
    expected = torch.stack([logits[:, [1, 4]].mean(1), logits[:, [0, 2]].mean(1), logits[:, [3]].mean(1)], dim=1)
    assert torch.allclose(merged, expected)
    assert torch.equal(merger.labels, torch.tensor([0, 1, 2]))
    try:
        TrackMerger(keys, torch.tensor([1, 0, 2, 2, 0]))
    except ValueError:
        pass
    else:
        raise AssertionError("inconsistent track labels must be refused")


def test_grid_expansion() -> None:
    settings = get_all_probe_settings(load_yaml(GRID)["grid"], num_layers=25)
    assert len(settings) == 26 * 144
    assert all(s["dropout"] == 0 for s in settings if not s["hidden_layers"])
    sizes = {k: len(v) for k, v in group_batchable_settings(settings).items()}
    assert sizes == {((), 64): 468, ((), 256): 468, ((512,), 64): 1404, ((512,), 256): 1404}, sizes


def test_merge_cfg() -> None:
    grid_search_cfg = load_yaml(GRID)
    assert merge_cfg(grid_search_cfg, load_yaml(GS_CONFIG)) == {
        "seed": 1234, "precision": "bf16", "max_epochs": 100, "activation": "torch.nn.ReLU",
        "optimizer": {"betas": (0.9, 0.999), "eps": 1e-8},
        "early_stopping": {"patience": 20, "min_delta": 0.0},
        "lr_plateau": {"factor": 0.5, "patience": 6, "threshold": 1e-4, "threshold_mode": "rel", "cooldown": 0,
                       "min_lr": 0.0, "eps": 1e-8},
        "out_dim": 24, "monitor": "val/weighted_score", "monitor_metric": "weighted_score"}
    raw = grid_search_cfg["training"]
    for bad in ({**raw, "warmup": 3}, {**raw, "lr_plateau": {**raw["lr_plateau"], "mode": "min"}}):
        try:
            merge_cfg({**grid_search_cfg, "training": bad}, load_yaml(GS_CONFIG))
        except ValueError:
            continue
        raise AssertionError("an unknown training key must be refused")
    for config, monitor in (("probe.MuQ.GTZANGenre.yaml", "val/acc"), ("probe.MERT-v1-95M.MTGTop50.yaml", "val/auroc")):
        assert merge_cfg(grid_search_cfg, load_yaml(ROOT / "configs" / config))["monitor"] == monitor


def test_run_end_to_end(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(0)
    num_layers, in_dim = 3, 8
    features = tmp_path / "features"
    features.mkdir()
    for split, tracks in (("train", 12), ("val", 4), ("test", 4)):
        track_labels = torch.randint(24, (tracks,), generator=gen)
        labels = track_labels.repeat_interleave(4)
        feats = torch.randn(len(labels), num_layers, in_dim, generator=gen)
        feats[:, :, 0] += labels[:, None] / 4                       # some signal
        keys = [f"{split}{i // 4}" for i in range(len(labels))]
        torch.save({"feats": feats, "labels": labels, "keys": keys}, features / f"{split}.pt")
    (features / "meta.json").write_text("{}")
    cfg = load_yaml(GS_CONFIG)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    grid = {"layer": ["each", "weighted_sum"], "standardize": [False, True],
            "hidden_layers": [[], [16]], "batch_size": [16], "lr": [1e-3], "dropout": [0.5], "weight_decay": [0.0]}
    training = {**load_yaml(GRID)["training"], "max_epochs": 3}
    (tmp_path / "grid.yaml").write_text(yaml.safe_dump({"grid": grid, "training": training}))
    out = tmp_path / "results"
    subprocess.run([sys.executable, "-m", "marble.grid_search.run", "-c", str(tmp_path / "config.yaml"),
                    "--grid", str(tmp_path / "grid.yaml"), "--cache_dir", str(features), "--out", str(out)],
                   cwd=ROOT, check=True)
    report = json.loads((out / "results.json").read_text())
    probes = report["probes"]
    assert len(probes) == (num_layers + 1) * 2 * 2
    assert all("test" not in p for p in probes)
    for protocol in ("best_epoch", "last_epoch"):
        winners = report["winners"][protocol]
        assert set(winners) == {"all", "layer_0", "layer_1", "layer_2", "layer_weighted_sum"}
        assert winners["all"]["val"][protocol] == max(p["val"][protocol] for p in probes)
        assert all(set(w["test"]) == {"best_epoch", "last_epoch"} for w in winners.values())
        assert set(winners["all"]["test"][protocol]) == {"acc", "weighted_score"}
    curves = torch.load(out / "curves.pt")["val_curve"]
    assert curves.shape == (len(probes), 3)
    for i, p in enumerate(probes):                      # last epoch = the probe's own final epoch, NaN after it
        assert p["val"]["last_epoch"] == curves[i, p["epochs"] - 1].item()
        assert curves[i, p["epochs"]:].isnan().all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            with tempfile.TemporaryDirectory() as tmp:
                kwargs = {"tmp_path": Path(tmp)} if "tmp_path" in inspect.signature(fn).parameters else {}
                fn(**kwargs)
            print(f"passed {name}", flush=True)
