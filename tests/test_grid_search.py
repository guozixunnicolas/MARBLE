"""
Tests for marble.grid_search:
    - a stack of probes trains exactly like MARBLE's own modules trained one by one with torch Adam: clip-level
      (LayerSelector / LayerWeightedSum, TimeAvgPool, MLPDecoder, cross-entropy) and frame-level (MLPDecoderKeepTime,
      ChordCrossEntropyLoss, one row per frame);
    - train_stacks (two batch sizes sharing one data pass, shuffles, plateau, early stopping, best and last epoch)
      matches the same probes trained one at a time with torch Adam, ReduceLROnPlateau and Lightning EarlyStopping,
      with cross-entropy (GS) and with BCE on multi-hot tags (MTT), also when a batch is read in smaller chunks
      whose gradients add up;
    - per-probe dropout, ReduceLROnPlateau and EarlyStopping behave like nn.Dropout, torch and Lightning;
    - under bf16 autocast, bf16 probe input gives exactly the logits of float32 input (GPU only);
    - every MONITOR_METRICS entry equals its metric class as MARBLE logs it (per segment batch by batch, or per
      song; chord accuracy per batch; beat F-measure over the split), ties and tags without positives included;
    - the batched DBN (dbn.py) gives madmom's beats at the frame rates of MARBLE's beat configs;
    - every LOSSES entry gives MARBLE's loss (several weighted losses for beat tracking) and output transform;
      unsupported settings are refused;
    - validation and test scores of clip-level and frame-level tasks (chords, beat tracking with madmom's DBN)
      equal MARBLE's probe computation;
    - the per-frame cache (bf16 on disk, labels cropped, frame sums), track merging, grid expansion with probe
      chunks, and end-to-end runs on synthetic features for GS, MTT, EMO and Chords1217.
Run with pytest, or without it from the MARBLE root: PYTHONPATH=. python tests/test_grid_search.py
"""
import copy
import inspect
import json
import math
import subprocess
import sys
import tempfile
import types
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from lightning.pytorch.callbacks import EarlyStopping

from marble.core.base_task import BaseTask
from marble.core.utils import get_obj_from_str, instantiate_from_config
from marble.grid_search.dbn import BatchedDBN
from marble.grid_search.extract import extract_split, load_split
from marble.grid_search.run import normalize_data, per_probe_loss, score_test_split, validation_scores, zscore_stats
from marble.grid_search.scoring import (LOSSES, MONITOR_METRICS, VALIDATE_PER_SONG, TrackMerger, average_ranks,
                                        identity, macro_auroc, metric_score, monitor_factory)
from marble.grid_search.stacked import (ProbeGroup, StackedAdam, StackedEarlyStop, StackedPlateau, StackedProbes,
                                        adam_update, adam_update_gpu, dropout, train_stacks)
from marble.grid_search.utils import get_all_probe_settings, group_batchable_settings, load_yaml, merge_cfg
from marble.modules.decoders import MLPDecoder, MLPDecoderKeepTime
from marble.modules.transforms import LayerSelector, LayerWeightedSum, TimeAvgPool
from marble.tasks.GTZANBeatTracking.madmom.beats import DBNBeatTrackingProcessor
from marble.utils.utils import times_to_mask

ROOT = Path(__file__).resolve().parents[1]
GS_CONFIG = ROOT / "configs/probe.MERT-v1-95M.GS.yaml"
GTZAN_CONFIG = ROOT / "configs/probe.MERT-v1-95M.GTZANGenre.yaml"      # accuracy
MTT_CONFIG = ROOT / "configs/probe.MERT-v1-95M.MTT.yaml"              # multi-label: BCE, macro AUROC
EMO_CONFIG = ROOT / "configs/probe.MERT-v1-95M.EMO.yaml"              # regression: MSE, R²
CHORD_CONFIG = ROOT / "configs/probe.MERT-v1-95M.Chords1217.yaml"     # per frame: chord CE, chord accuracy
BEAT_CONFIG = ROOT / "configs/probe.MERT-v1-95M.GTZANBeatTracking.yaml"   # per frame: 3 weighted losses, DBN
GRID = ROOT / "configs/grid_search/jukemir.yaml"


def _marble_probe(layer: int, num_layers: int, in_dim: int, hidden: list, out_dim: int,
                  per_frame: bool = False) -> torch.nn.ModuleList:
    """MARBLE's own probe head for one setting (dropout 0, so its training is deterministic)."""
    head = LayerWeightedSum(num_layers) if layer < 0 else LayerSelector([layer])
    decoder = (MLPDecoderKeepTime if per_frame else MLPDecoder)(
        in_dim=in_dim, out_dim=out_dim, hidden_layers=hidden, activation_fn={"class_path": "torch.nn.ReLU"}, dropout=0.0)
    return torch.nn.ModuleList([head, torch.nn.Identity() if per_frame else TimeAvgPool(), decoder])


def _marble_forward(probe: torch.nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    """
    x: [B, L, H] time-averaged features (each layer as a [B, 1, H] state) or [B, L, T, H] frames -> logits [B, C]
    or [B, T, C], through MARBLE's modules.
    """
    x = x[:, :, None] if x.dim() == 3 else x
    hidden_states = tuple(x[:, l] for l in range(x.shape[1]))
    return probe[2](probe[1](probe[0](hidden_states)))


def _marble_copy(model: StackedProbes, p: int, layer: torch.Tensor, num_layers: int, in_dim: int, hidden: list,
                 out_dim: int, per_frame: bool = False) -> torch.nn.ModuleList:
    """MARBLE's modules for probe p of a stack, holding the stack's current weights of that probe."""
    probe = _marble_probe(int(layer[p]), num_layers, in_dim, hidden, out_dim, per_frame)
    linears = [m for m in probe[2].net if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for lin, w, b in zip(linears, model.weights, model.biases):
            lin.weight.copy_(w[p].T)
            lin.bias.copy_(b[p, 0])
        if layer[p] < 0:
            probe[0].conv.weight.copy_(model.mix_weight[p].view(1, -1, 1))
            probe[0].conv.bias.copy_(model.mix_bias[p:p + 1])
    return probe


def _frame_stats(feats: torch.Tensor) -> dict:
    """The frame sums extract.py stores for a per-frame split [N, L, T, H]."""
    return {"frame_sum": feats.double().sum(dim=(0, 2)), "frame_sq_sum": feats.double().square().sum(dim=(0, 2))}


def _check_stack_matches_marble(hidden: list, per_frame: bool) -> None:
    torch.manual_seed(0)
    n, num_layers, in_dim, out_dim, batch, steps, frames = 40, 4, 6, 5, 8, 25, 3
    feats = torch.randn((n, num_layers, frames, in_dim) if per_frame else (n, num_layers, in_dim))
    y = torch.randint(out_dim, (n, frames) if per_frame else (n,))
    if per_frame:
        y[torch.rand(y.shape) < 0.3] = -1                                  # chord frames MARBLE ignores
    split = {"feats": feats, **(_frame_stats(feats) if per_frame else {})}
    mean, std = (s.double() for s in zscore_stats(split, per_frame, "cpu"))
    zscored = (feats - mean[:, None]) / std[:, None] if per_frame else (feats - mean) / std
    (loss_cfg,) = load_yaml(CHORD_CONFIG if per_frame else GS_CONFIG)["model"]["init_args"]["losses"]
    loss_fn, marble_loss = per_probe_loss([loss_cfg], [1.0]), instantiate_from_config(loss_cfg)
    layer = torch.tensor([0, 3, -1, -1])
    standardize = torch.tensor([False, True, False, True])
    lr = torch.tensor([1e-2, 1e-3, 3e-3, 1e-2], dtype=torch.float64)
    wd = torch.tensor([0.0, 1e-3, 1e-4, 1e-2], dtype=torch.float64)
    model = StackedProbes(layer, standardize, torch.zeros(4), num_layers, in_dim, tuple(hidden), out_dim,
                          torch.nn.ReLU())
    opt = StackedAdam(model, lr.clone(), wd)

    probes = [_marble_copy(model, p, layer, num_layers, in_dim, hidden, out_dim, per_frame) for p in range(4)]
    optims = [torch.optim.Adam(probes[p].parameters(), lr=float(lr[p]), weight_decay=float(wd[p])) for p in range(4)]

    gen = torch.Generator().manual_seed(1)
    active = torch.ones(4, dtype=torch.bool)
    for _ in range(steps):
        idx = torch.randint(n, (batch,), generator=gen)                    # every probe on the same segments
        model.train()
        x, rows_y = normalize_data(feats[idx], y[idx], mean, std)
        loss = loss_fn(model(x), rows_y)
        model.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step(active)
        for p in range(4):
            out = _marble_forward(probes[p], (zscored if standardize[p] else feats)[idx])
            optims[p].zero_grad()
            marble_loss(out, y[idx]).backward()
            optims[p].step()

    model.eval()
    with torch.no_grad():
        stacked = model(normalize_data(feats, y, mean, std)[0])                    # [P, rows, C]
        for p in range(4):
            separate = _marble_forward(probes[p], zscored if standardize[p] else feats).reshape(-1, out_dim)
            assert torch.allclose(stacked[p], separate, atol=1e-10), (hidden, per_frame, p)

    # An inactive probe keeps its parameters.
    before = [w.detach().clone() for w in model.weights]
    model.train()
    x, rows_y = normalize_data(feats[:batch], y[:batch], mean, std)
    loss = loss_fn(model(x), rows_y).sum()
    model.zero_grad(set_to_none=True)
    loss.backward()
    opt.step(torch.tensor([False, True, True, True]))
    assert all(torch.equal(w[0], b[0]) for w, b in zip(model.weights, before))
    assert not all(torch.equal(w[1], b[1]) for w, b in zip(model.weights, before))


def test_stack_matches_marble_modules() -> None:
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)                    # exact comparison
    try:
        for per_frame in (False, True):
            _check_stack_matches_marble(hidden=[], per_frame=per_frame)       # linear probe
            _check_stack_matches_marble(hidden=[7], per_frame=per_frame)      # MLP probe
    finally:
        torch.set_default_dtype(default)


def _check_train_stacks_match_serial(hidden: list, multilabel: bool = False, micro_batch_size: int | None = None
                                     ) -> float:
    """
    Train 6 probes with train_stacks, as two stacks of batch size 12 and 4 sharing every epoch's shuffle, and the
    same 6 one at a time (MARBLE's modules, torch Adam and ReduceLROnPlateau, Lightning EarlyStopping) on the same
    shuffles, in whole batches; compare every result train_stacks returns. float32, as in real runs: values agree up
    to rounding, decisions (epochs, stopping, best epoch) exactly.
    Input:
        hidden: MLP hidden layers ([] = linear probe)
        multilabel: False = classes with cross-entropy (GS config's loss), True = multi-hot tags with BCE (MTT's)
        micro_batch_size: train_stacks's; 4 = batches of 12 from 3 chunks of 4 (the last, of 10: 4 + 4 + 2)
    Output:
        the largest difference between the two, over all compared values
    """
    torch.manual_seed(0)
    num_layers, in_dim, out_dim, max_epochs, tol = 4, 6, 5, 15, 1e-4
    n_train, n_val, n_test = 46, 30, 20                    # batches of 12: 3 + a short one of 10; of 4: 11 + 2
    feats = torch.randn(n_train + n_val + n_test, num_layers, in_dim)
    scores = feats[:, 1] @ torch.randn(in_dim, out_dim)                       # learnable from layer 1 ...
    if multilabel:
        labels = (scores > 0).int()                                           # multi-hot tags, as MTT's datamodule
        noisy = torch.rand(labels.shape) < 0.2
        labels[noisy] = 1 - labels[noisy]                                     # ... with 20% label noise
    else:
        labels = scores.argmax(-1)
        noisy = torch.rand(len(labels)) < 0.2
        labels[noisy] = torch.randint(out_dim, (int(noisy.sum()),))           # ... with 20% label noise
    mean, std = zscore_stats({"feats": feats[:n_train]}, False, "cpu")
    x_all, _ = normalize_data(feats, labels, mean, std)                              # [2, N, L, H]: raw, z-scored
    x, x_val, x_test = x_all[:, :n_train], x_all[:, n_train:n_train + n_val], x_all[:, n_train + n_val:]
    y, y_val = labels[:n_train], labels[n_train:n_train + n_val]
    layer = torch.tensor([0, 1, -1, 3, -1, 1])
    standardize = torch.tensor([False, True, False, True, True, False])
    lr = torch.tensor([3e-2, 1e-2, 3e-2, 3e-3, 1e-2, 1e-1], dtype=torch.float64)
    wd = torch.tensor([0.0, 1e-3, 1e-2, 0.0, 1e-4, 1e-3], dtype=torch.float64)
    plateau_kwargs = dict(factor=0.5, patience=1, threshold=1e-4, threshold_mode="rel", cooldown=0, min_lr=0.0,
                          eps=1e-8)
    es_patience = 3
    members = {12: [0, 1, 2], 4: [3, 4, 5]}                                   # batch size -> probes of its stack

    stacks, serial = [], {}
    for size, idx in members.items():
        model = StackedProbes(layer[idx], standardize[idx], torch.zeros(len(idx)), num_layers, in_dim, tuple(hidden),
                              out_dim, torch.nn.ReLU())
        opt = StackedAdam(model, lr[idx].clone(), wd[idx])
        stacks.append(ProbeGroup(model, opt, StackedPlateau(opt, **plateau_kwargs),
                                 StackedEarlyStop(len(idx), patience=es_patience, min_delta=0.0,
                                                  device=torch.device("cpu")),
                                 size))
        serial.update({p: _marble_copy(model, j, layer[idx], num_layers, in_dim, hidden, out_dim)
                       for j, p in enumerate(idx)})

    (loss_cfg,) = load_yaml(MTT_CONFIG if multilabel else GS_CONFIG)["model"]["init_args"]["losses"]
    loss_fn = per_probe_loss([loss_cfg], [1.0])
    marble_loss = instantiate_from_config(loss_cfg)
    serial_loss = lambda logits, target: marble_loss(logits, target.to(logits.dtype) if multilabel else target)

    def evaluate(models: list) -> list:
        for m in models:
            m.eval()
        with torch.no_grad():
            return [-loss_fn(m(x_val), y_val).double() for m in models]

    # The shuffles have their own generator, so other random draws (dropout) do not change them. Seed 12: in every
    # case some probes stop early and some reach max_epochs, so both endings are compared
    orders, shuffle = [], torch.Generator().manual_seed(12)
    def epoch_batches(size: int):
        order = torch.randperm(n_train, generator=shuffle)
        orders.append(order)
        return ((feats[:n_train][i], y[i]) for i in order.split(size))

    records = train_stacks(stacks, epoch_batches, partial(normalize_data, mean=mean, std=std), loss_fn, evaluate,
                           max_epochs, micro_batch_size)

    def train_serial(p: int, size: int) -> dict:
        """Probe p alone, on the shuffles train_stacks drew."""
        probe, s = serial[p], int(standardize[p])
        opt_p = torch.optim.Adam(probe.parameters(), lr=float(lr[p]), weight_decay=float(wd[p]))
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_p, mode="max", **plateau_kwargs)
        es = EarlyStopping(monitor="val", mode="max", patience=es_patience)
        out = {"val_curve": [], "best_val": -math.inf, "stopped": False}
        for epoch, order in enumerate(orders):
            probe.train()
            for idx in order.split(size):
                loss = serial_loss(_marble_forward(probe, x[s, idx]), y[idx])
                opt_p.zero_grad()
                loss.backward()
                opt_p.step()
            probe.eval()
            with torch.no_grad():
                val = -serial_loss(_marble_forward(probe, x_val[s]), y_val).double()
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

    max_diff, stopped = 0.0, []
    for stack, record, (size, idx) in zip(stacks, records, members.items()):
        test_logits = {}
        for weights in ("best_params", "last_params"):                # the stack's probes at those weights
            model = copy.deepcopy(stack.model).eval()
            for name, param in model.named_parameters():
                param.data.copy_(record[weights][name])
            with torch.no_grad():
                test_logits[weights] = model(x_test)
        stopped.append(record["stopped"])
        for j, p in enumerate(idx):
            ref = train_serial(p, size)
            n_ep = ref["epochs"]
            assert (int(record["epochs"][j]), bool(record["stopped"][j]), int(record["best_epoch"][j])) == \
                (n_ep, ref["stopped"], ref["best_epoch"]), (hidden, multilabel, p)
            assert record["val_curve"][j, n_ep:].isnan().all(), (hidden, multilabel, p)
            pairs = [(record["val_curve"][j, :n_ep], torch.tensor(ref["val_curve"], dtype=torch.float64)),
                     (record["best_val"][j], torch.tensor(ref["best_val"], dtype=torch.float64)),
                     (record["last_val"][j], torch.tensor(ref["last_val"], dtype=torch.float64)),
                     (test_logits["best_params"][j], ref["best_test_logits"]),
                     (test_logits["last_params"][j], ref["last_test_logits"])]
            diff = max(float((a - b).abs().max()) for a, b in pairs)
            assert diff < tol, (hidden, multilabel, p, diff)
            max_diff = max(max_diff, diff)
    # The test exercised both ways a probe ends, so "best" and "last" differ for some probes
    stopped = torch.cat(stopped)
    assert stopped.any() and not stopped.all(), stopped
    return max_diff


def test_train_stacks_match_serial() -> None:
    for hidden, multilabel in (([], False), ([7], False), ([], True), ([7], True)):    # linear and MLP probes
        for micro_batch_size in (None, 4):
            diff = _check_train_stacks_match_serial(hidden, multilabel, micro_batch_size)
            print(f"train_stacks vs serial, hidden {hidden}, multilabel {multilabel}, micro batch {micro_batch_size}: "
                  f"max difference {diff:.1e}")


def test_single_layer_stack_matches_marble() -> None:
    """A stack without weighted-sum probes (its input gathered in one step) gives each probe MARBLE's output, on raw
    and z-scored features, per clip and per frame."""
    torch.manual_seed(0)
    num_layers, in_dim, out_dim = 4, 6, 5
    layer, standardize = torch.tensor([0, 3, 1, 3]), torch.tensor([False, True, True, False])
    model = StackedProbes(layer, standardize, torch.zeros(4), num_layers, in_dim, (7,), out_dim, torch.nn.ReLU()).eval()
    for per_frame in (False, True):
        feats = torch.randn((10, num_layers, 3, in_dim) if per_frame else (10, num_layers, in_dim))
        mean, std = torch.randn(num_layers, in_dim), torch.rand(num_layers, in_dim) + 0.5
        x, _ = normalize_data(feats, torch.zeros(10, 3) if per_frame else torch.zeros(10), mean, std)
        zscored = (feats - mean[:, None]) / std[:, None] if per_frame else (feats - mean) / std
        with torch.no_grad():
            logits = model(x)                                                    # [P, R, C]
            for p in range(4):
                probe = _marble_copy(model, p, layer, num_layers, in_dim, [7], out_dim, per_frame).eval()
                expected = _marble_forward(probe, zscored if standardize[p] else feats)
                torch.testing.assert_close(logits[p], expected.reshape(-1, out_dim))


def test_dropout_rate_and_scale() -> None:
    torch.manual_seed(0)
    rates = [0.0, 0.25, 0.25, 0.75, 0.25]                       # runs of one and of several probes
    x = torch.ones(len(rates), 2000, 100)
    out = dropout(x, rates)
    zero = (out == 0).float().mean(dim=(1, 2))
    assert torch.allclose(zero, torch.tensor(rates), atol=0.01), zero
    for i, rate in enumerate(rates):
        kept = out[i][out[i] != 0]
        assert torch.allclose(kept, torch.full_like(kept, 1 / (1 - rate)))
    assert not torch.equal(out[1], out[2])                      # probes of one run draw their own masks


def test_bf16_input_gives_same_logits() -> None:
    """Under bf16 autocast, feeding the probes bf16 features (normalize_data's dtype) changes no logit."""
    if not torch.cuda.is_available():
        print("no GPU: skipped")
        return
    torch.manual_seed(0)
    num_layers, in_dim, out_dim = 4, 16, 5
    feats, labels = torch.randn(6, num_layers, 20, in_dim), torch.randint(out_dim, (6, 20))     # per frame
    mean, std = torch.randn(num_layers, in_dim).cuda(), torch.rand(num_layers, in_dim).cuda() + 0.5
    model = StackedProbes(torch.tensor([0, 3, -1, -1]), torch.tensor([False, True, False, True]), torch.zeros(4),
                          num_layers, in_dim, (8,), out_dim, torch.nn.ReLU(), torch.bfloat16).cuda().eval()
    with torch.no_grad():
        fp32 = model(normalize_data(feats, labels, mean, std)[0])
        bf16 = model(normalize_data(feats, labels, mean, std, torch.bfloat16)[0])
    assert torch.equal(fp32, bf16)


def test_compiled_adam_matches_plain() -> None:
    """On the GPU, Adam's update compiled into one kernel matches the plain one to rounding, for every parameter shape
    of a stack; a stopped probe (learning rate 0) keeps its parameters."""
    if not torch.cuda.is_available():
        print("no GPU: skipped")
        return
    torch.manual_seed(0)
    lr = torch.tensor([1e-2, 1e-3, 0.0, 3e-3, 1e-4], device="cuda")
    wd = torch.tensor([0.0, 1e-3, 1e-4, 1e-2, 0.0], device="cuda")
    for shape in [(5, 7, 6), (5, 1, 6), (5, 4), (5,)]:              # weights, biases, mix_weight, mix_bias
        per_probe = lambda values: values.view(-1, *[1] * (len(shape) - 1))
        p0 = torch.randn(shape, device="cuda")
        states = {name: [p0.clone(), torch.zeros_like(p0), torch.zeros_like(p0)] for name in ("plain", "compiled")}
        t = torch.zeros((), dtype=torch.float64, device="cuda")
        for _ in range(5):
            t += 1
            grad = torch.randn(shape, device="cuda")
            for name, update in (("plain", adam_update), ("compiled", adam_update_gpu)):
                update(*states[name][:1], grad, *states[name][1:], per_probe(lr), per_probe(wd), t, 0.9, 0.999, 1e-8)
        for plain, compiled in zip(states["plain"], states["compiled"]):
            torch.testing.assert_close(compiled, plain, rtol=1e-5, atol=1e-7)
        assert torch.equal(states["compiled"][0][2], p0[2])          # learning rate 0: unchanged

    # StackedAdam on stacks of new probe counts compiles nothing again (past 8 compiles torch.compile would fall back
    # to the plain update)
    def train_step(n_probes: int) -> None:
        model = StackedProbes(torch.tensor([0, -1] * (n_probes // 2)), torch.zeros(n_probes, dtype=torch.bool),
                              torch.zeros(n_probes), 4, 6, (7,), 5, torch.nn.ReLU()).cuda()
        opt = StackedAdam(model, torch.full((n_probes,), 1e-3, dtype=torch.float64, device="cuda"),
                          torch.zeros(n_probes, dtype=torch.float64, device="cuda"))
        model(torch.randn(2, 3, 4, 6, device="cuda")).sum().backward()          # x: [raw/z-scored, R, L, H]
        opt.step(torch.ones(n_probes, dtype=torch.bool, device="cuda"))

    train_step(4)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for n_probes in (6, 10, 14):
            train_step(n_probes)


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
    tags = torch.tensor([[1, 0, 1], [0, 1, 0], [0, 0, 1]])        # multi-hot tags of tracks a, b, c
    multi_hot = tags[[1, 0, 1, 2, 0]]                               # per clip, keys b, a, b, c, a
    assert torch.equal(TrackMerger(keys, multi_hot).labels, tags)
    multi_hot[2, 0] = 1 - multi_hot[2, 0]                           # one clip of b disagrees on one tag
    try:
        TrackMerger(keys, multi_hot)
    except ValueError:
        pass
    else:
        raise AssertionError("inconsistent multi-hot track labels must be refused")


def _classes_case(n_probes: int, gen: torch.Generator, num_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits [P, 200, C] and class labels [200]; probe 1 always predicts the label (a perfect probe)."""
    labels = torch.randint(num_classes, (200,), generator=gen)
    preds = torch.randn(n_probes, 200, num_classes, generator=gen)
    preds[1] += 10 * F.one_hot(labels, num_classes)
    return preds, labels


def _auroc_case(n_probes: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """MTT-like predictions [P, 200, 50] (probabilities) and tags [200, 50], with the hard cases."""
    labels = (torch.rand(200, 50, generator=gen) < 0.1).int()
    labels[:, 3], labels[:, 7] = 0, 1                               # a tag without positives, one without negatives
    preds = torch.sigmoid(torch.randn(n_probes, 200, 50, generator=gen)).bfloat16().float()   # bf16: many ties
    preds[1, :, 5] = 0.5                                            # one probe gives a whole tag a single value
    return preds, labels


def _r2_case(n_probes: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """EMO-like predictions [P, 200, 2] from good to bad, the last one exact (RSS = 0), and targets [200, 2]."""
    y = torch.randn(200, 2, generator=gen)
    noise = torch.linspace(3.0, 0.0, n_probes)[:, None, None]
    return y + noise * torch.randn(n_probes, 200, 2, generator=gen), y


# Every clip-level MONITOR_METRICS entry, tested on the MARBLE config that monitors it: (config, metric, test data)
MONITOR_CASES = {"torchmetrics.Accuracy": (GTZAN_CONFIG, "acc", lambda p, g: _classes_case(p, g, 10)),
                 "marble.tasks.GS.probe.KeyWeightedScore": (GS_CONFIG, "weighted_score",
                                                            lambda p, g: _classes_case(p, g, 24)),
                 "torchmetrics.AUROC": (MTT_CONFIG, "auroc", _auroc_case),
                 "torchmetrics.R2Score": (EMO_CONFIG, "r2", _r2_case)}


def test_monitor_scorers_match_torchmetrics() -> None:
    assert set(MONITOR_CASES) == {k for k, e in MONITOR_METRICS.items() if "scorer" in e}, \
        "every clip-level MONITOR_METRICS entry needs a test case"
    assert torch.equal(average_ranks(torch.tensor([0.3, 0.1, 0.3])), torch.tensor([2.5, 1.0, 2.5]))
    gen = torch.Generator().manual_seed(1)
    n_probes, batch = 5, 48                                          # 200 segments: 4 batches of 48 and one of 8
    for path, (config, name, make_case) in MONITOR_CASES.items():
        metric_cfg = load_yaml(config)["model"]["init_args"]["metrics"]["val"][name]
        assert metric_cfg["class_path"] == path
        preds, labels = make_case(n_probes, gen)
        merger = TrackMerger(range(len(labels)), labels)            # a key per segment

        def monitored(batch_size: int | None) -> torch.Tensor:
            monitor = monitor_factory(name, metric_cfg, identity, merger, batch_size)()
            for chunk in preds.split(64, dim=1):                     # our validation batches
                monitor.update(chunk, None)
            return monitor.compute()

        whole, batched = monitored(None), monitored(batch)
        for p in range(n_probes):                                   # each probe against the metric class alone
            expected = metric_score(metric_cfg, preds[p], labels)
            assert math.isclose(float(whole[p]), expected, rel_tol=1e-5, abs_tol=1e-6), (path, p, whole[p], expected)
            expected = sum(metric_score(metric_cfg, preds[p, s:s + batch], labels[s:s + batch])
                           * len(labels[s:s + batch]) for s in range(0, len(labels), batch)) / len(labels)
            assert math.isclose(float(batched[p]), expected, rel_tol=1e-5, abs_tol=1e-6), (path, p)
        diverged = preds.clone()
        diverged[2, 0, 0] = math.nan
        score = MONITOR_METRICS[path]["scorer"](diverged, labels)
        assert score[2].isnan() and not score[[0, 1, 3, 4]].isnan().any(), path
    preds, labels = _auroc_case(n_probes, gen)                      # several probe chunks give the same scores
    assert torch.equal(macro_auroc(preds, labels, chunk=2), macro_auroc(preds, labels))

    # Refused: a metric not in MONITOR_METRICS (KeyError); a listed metric with another value of a listed setting,
    # or with a setting not listed (ValueError)
    val_metrics = load_yaml(MTT_CONFIG)["model"]["init_args"]["metrics"]["val"]
    auroc = val_metrics["auroc"]
    auroc_micro = {**auroc, "init_args": {**auroc["init_args"], "average": "micro"}}
    auroc_partial = {**auroc, "init_args": {**auroc["init_args"], "max_fpr": 0.5}}
    for cfg, error in ((val_metrics["f1"], KeyError), (auroc_micro, ValueError), (auroc_partial, ValueError)):
        try:
            monitor_factory("auroc", cfg, identity, None, None)
        except error:
            continue
        raise AssertionError(f"{cfg} must be refused with {error.__name__}")


def test_chord_monitor_matches_marble() -> None:
    """
    Chord accuracy as MARBLE logs it: ChordAccuracy's value on each validation batch of the config's batch size,
    averaged over batches weighted by batch size; a batch without valid frames counts 0.
    """
    assert {k for k, e in MONITOR_METRICS.items() if "monitor" in e} == {
        "marble.tasks.Chords1217.probe.ChordAccuracy", "marble.tasks.GTZANBeatTracking.metrics.TimeEventFMeasure"}, \
        "every frame-level MONITOR_METRICS entry needs a test (this one and test_beat_monitor_matches_marble)"
    task_cfg = load_yaml(CHORD_CONFIG)
    metric_cfg = task_cfg["model"]["init_args"]["metrics"]["val"]["acc"]
    batch = task_cfg["data"]["init_args"]["batch_size"]
    gen = torch.Generator().manual_seed(5)
    n_probes, segments, frames, classes = 4, 20, 6, 25
    labels = torch.randint(classes, (segments, frames), generator=gen)
    labels[torch.rand(labels.shape, generator=gen) < 0.3] = -1
    labels[16:] = -1                                                 # MARBLE's last batch: no valid frame
    logits = torch.randn(n_probes, segments, frames, classes, generator=gen)
    logits[1] += 10 * F.one_hot(labels.clamp(min=0), classes)
    monitor = monitor_factory("acc", metric_cfg, identity, None, batch)()
    for start, stop in ((0, 16), (16, segments)):                    # our validation batches
        monitor.update(logits[:, start:stop].flatten(1, 2), labels[start:stop])
    score = monitor.compute()
    for p in range(n_probes):
        metric = instantiate_from_config(metric_cfg)
        expected = sum(float(metric(logits[p, s:s + batch], labels[s:s + batch])) * len(labels[s:s + batch])
                       for s in range(0, segments, batch)) / segments
        assert math.isclose(float(score[p]), expected, rel_tol=1e-6), (p, score[p], expected)   # MARBLE: float32


def _beat_activations(fps: int, frames: int, gen: torch.Generator) -> torch.Tensor:
    """Beat activations [13, frames]: noisy pulses at 5 tempi, random, constant (ties), near-zero, zero, 0/1."""
    t = torch.arange(frames)
    rows = []
    for bpm in (60, 87, 120, 151, 200):
        period = 60 * fps / bpm
        offset = (t - float(torch.rand(1, generator=gen)) * period + period / 2) % period - period / 2
        rows.append((0.8 * torch.exp(-0.5 * (offset / 1.5) ** 2) + 0.2 * torch.rand(frames, generator=gen)))
    rows += [torch.rand(frames, generator=gen) for _ in range(4)]
    rows += [torch.full((frames,), 0.5), torch.full((frames,), 1e-6), torch.zeros(frames), (t % 20 == 0).float()]
    return torch.stack(rows).float()


def test_batched_dbn_matches_madmom() -> None:
    """
    BatchedDBN gives the beats of madmom's DBNBeatTrackingProcessor (MARBLE's beat decoding, as a mask by
    times_to_mask) at every frame rate of MARBLE's beat configs, in chunks; on the GPU when there is one.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator().manual_seed(9)
    for fps in (25, 50, 75):
        frames = 6 * fps
        act = _beat_activations(fps, frames, gen)
        dbn = DBNBeatTrackingProcessor(fps=fps)
        expected = torch.stack([torch.from_numpy(times_to_mask(dbn(a.numpy()), frames, fps) > 0) for a in act])
        for chunk in (len(act), 4):
            beats = BatchedDBN(fps).beats(act.to(device), chunk=chunk).cpu()
            for i in range(len(act)):
                assert torch.equal(beats[i], expected[i]), (fps, chunk, i, beats[i].nonzero().flatten(),
                                                            expected[i].nonzero().flatten())


def test_beat_monitor_matches_marble() -> None:
    """
    The beat and downbeat F-measure as MARBLE's validation computes it: madmom's DBN on the sigmoid of each
    segment's head, TimeEventFMeasure accumulated over the split; reference beats closer together than the
    tolerance, a probe without any beat and a segment without reference beats included.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task_cfg = load_yaml(BEAT_CONFIG)
    metric_cfgs = task_cfg["model"]["init_args"]["metrics"]["val"]
    fps = metric_cfgs["beat_f1"]["init_args"]["label_freq"]
    gen = torch.Generator().manual_seed(10)
    segments, frames = 5, 6 * fps
    labels = torch.zeros(segments, frames, 2)
    for b in range(segments - 1):                                   # the last segment has no reference beats
        period = int(60 * fps / (80 + 25 * b))
        beats = torch.arange(int(torch.randint(period, (1,), generator=gen)), frames, period)
        labels[b, beats, 0] = 1
        labels[b, beats[::4], 1] = 1
    labels[0, 3, 0] = labels[0, 5, 0] = 1                            # two reference beats within one tolerance
    pulse = F.max_pool1d(labels.permute(0, 2, 1), 5, 1, 2).permute(0, 2, 1)          # [B, T, 2]
    logits = torch.randn(4, segments, frames, 3, generator=gen)
    logits[0, ..., :2] += 8 * pulse - 4                              # a good probe
    logits[1, ..., :2] += 8 * pulse.roll(4, dims=1) - 4              # beats a little late
    logits[3] = -200                                                 # sigmoid 0: no beats
    for name, head in (("beat_f1", 0), ("downbeat_f1", 1)):
        monitor = monitor_factory(name, metric_cfgs[name], torch.sigmoid, None, None)()
        for start, stop in ((0, 3), (3, segments)):                  # our validation batches
            monitor.update(logits[:, start:stop].flatten(1, 2).to(device), labels[start:stop].to(device))
        score = monitor.compute().cpu()
        dbn = DBNBeatTrackingProcessor(fps=fps)
        for p in range(len(logits)):                                 # MARBLE's validation_step, segment by segment
            metric = instantiate_from_config(metric_cfgs[name])
            for b in range(segments):
                est = dbn(torch.sigmoid(logits[p, b, :, head]).numpy())
                metric.update(torch.from_numpy(times_to_mask(est, frames, fps))[None], labels[b:b + 1, :, head])
            assert float(score[p]) == float(metric.compute()), (name, p, float(score[p]), float(metric.compute()))


def _loss_case(config: Path, n_probes: int, gen: torch.Generator) -> tuple:
    """Logits [P, R, C] and labels [R, ...] for a config's losses: R segments, or 4 segments x 6 frames."""
    r = 24
    return {GS_CONFIG: lambda: (torch.randn(n_probes, r, 24, generator=gen), torch.randint(24, (r,), generator=gen)),
            MTT_CONFIG: lambda: (torch.randn(n_probes, r, 50, generator=gen),
                                 (torch.rand(r, 50, generator=gen) < 0.3).int()),
            EMO_CONFIG: lambda: (torch.randn(n_probes, r, 2, generator=gen), torch.randn(r, 2, generator=gen)),
            CHORD_CONFIG: lambda: (torch.randn(n_probes, r, 25, generator=gen),
                                   torch.randint(-1, 25, (r,), generator=gen)),             # -1: ignored frames
            BEAT_CONFIG: lambda: (torch.randn(n_probes, r, 3, generator=gen),
                                  torch.randint(3, (r, 2), generator=gen) / 2),             # widened: 0, 0.5, 1
            }[config]()


def _marble_loss(task_args: dict, logits: torch.Tensor, labels: torch.Tensor, frames: int) -> torch.Tensor:
    """One probe's loss as MARBLE's probe computes it, on [B, C] / [B, T, C] logits (frame-level: B x frames rows)."""
    fns = [instantiate_from_config(cfg) for cfg in task_args["losses"]]
    weights = task_args.get("loss_weights", [1.0] * len(fns))
    if len(fns) > 1:                                                 # beat tracking: head k on label k
        return sum(w * fn(logits[:, k].view(-1, frames), labels[:, k].view(-1, frames))
                   for k, (fn, w) in enumerate(zip(fns, weights)) if w)
    path = task_args["losses"][0]["class_path"]
    if path.startswith("marble."):                                   # frame-level: [B, T, C], [B, T]
        return fns[0](logits.view(-1, frames, logits.shape[-1]), labels.view(-1, frames))
    return fns[0](logits, labels.to(logits.dtype) if LOSSES[path]["float_targets"] else labels)


TRANSFORMS = {"torch.nn.CrossEntropyLoss": identity, "torch.nn.BCEWithLogitsLoss": torch.sigmoid,
              "torch.nn.MSELoss": identity, "marble.tasks.Chords1217.probe.ChordCrossEntropyLoss": identity,
              "marble.tasks.GTZANBeatTracking.probe.CustomBCEWithLogitsLoss": torch.sigmoid}


def test_losses_match_marble() -> None:
    configs = (GS_CONFIG, MTT_CONFIG, EMO_CONFIG, CHORD_CONFIG, BEAT_CONFIG)
    covered = {cfg["class_path"] for c in configs for cfg, w in zip(
        load_yaml(c)["model"]["init_args"]["losses"], load_yaml(c)["model"]["init_args"].get("loss_weights", [1, 1, 1]))
        if w}
    assert covered == set(LOSSES) == set(TRANSFORMS), "every LOSSES entry needs a test case"
    gen = torch.Generator().manual_seed(2)
    n_probes, frames = 3, 6
    for config in configs:
        task_args = load_yaml(config)["model"]["init_args"]
        logits, labels = _loss_case(config, n_probes, gen)
        cases = [labels] + ([torch.full_like(labels, -1)] if config == CHORD_CONFIG else [])    # no valid frame: 0
        for y in cases:
            ours = per_probe_loss(task_args["losses"], task_args.get("loss_weights", [1.0]))(logits, y)
            expected = torch.stack([_marble_loss(task_args, logits[p], y, frames) for p in range(n_probes)])
            assert torch.allclose(ours, expected, atol=1e-6), (config.name, ours, expected)
    for path, transform in TRANSFORMS.items():
        assert torch.equal(LOSSES[path]["transform"](logits), transform(logits)), path
    beat = load_yaml(BEAT_CONFIG)["model"]["init_args"]["losses"]
    weighted = copy.deepcopy(beat)
    weighted[0]["init_args"]["pos_weight"] = 2.0                      # not what the torch loss computes: refused
    try:
        per_probe_loss(weighted, [1.0, 1.0, 0.0])
    except ValueError:
        pass
    else:
        raise AssertionError("a pos_weight must be refused")


def test_scores_match_marble_clip_level() -> None:
    """
    The per-epoch validation score of every probe equals what MARBLE's probe logs for it: the config's monitored
    metric on each validation batch (config batch size), averaged over batches weighted by size, or once per song
    (each song's segment logits averaged) for tasks in VALIDATE_PER_SONG, after the sigmoid for multi-label tasks.
    Test metrics are computed on song logits for every clip-level task.
    """
    gen = torch.Generator().manual_seed(3)
    num_layers, in_dim, tracks, clips = 3, 8, 40, 3
    keys = [f"t{i // clips}" for i in range(tracks * clips)]
    order = torch.randperm(len(keys), generator=gen)                # clips of a track are not adjacent
    keys = [keys[i] for i in order]
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    for config in (GS_CONFIG, MTT_CONFIG, EMO_CONFIG):
        task_cfg = load_yaml(config)
        train_cfg = merge_cfg(load_yaml(GRID), task_cfg)
        out_dim = train_cfg["out_dim"]
        monitor = train_cfg["monitor_metric"]
        metric_cfg = task_cfg["model"]["init_args"]["metrics"]["val"][monitor]
        batch = task_cfg["data"]["init_args"]["batch_size"]
        transform = LOSSES[task_cfg["model"]["init_args"]["losses"][0]["class_path"]]["transform"]
        track_labels = {GS_CONFIG: torch.randint(out_dim, (tracks,), generator=gen),
                        MTT_CONFIG: (torch.rand(tracks, out_dim, generator=gen) < 0.2).int(),
                        EMO_CONFIG: torch.randn(tracks, out_dim, generator=gen)}[config]
        labels = track_labels.repeat_interleave(clips, dim=0)[order]
        split = {"feats": torch.randn(len(keys), num_layers, in_dim, generator=gen), "labels": labels}
        mean, std = zscore_stats(split, False, "cpu")
        normalize = partial(normalize_data, mean=mean, std=std)
        model = StackedProbes(torch.tensor([0, 2, -1]), torch.tensor([False, True, True]), torch.zeros(3), num_layers,
                              in_dim, (16,), out_dim, torch.nn.ReLU()).eval()
        per_song = task_cfg["model"]["class_path"] in VALIDATE_PER_SONG           # GS, EMO: segments; MTT: songs
        val_keys = keys if per_song else range(len(keys))                           # as run.py's main
        new_monitor = monitor_factory(monitor, metric_cfg, transform, TrackMerger(val_keys, labels),
                                      None if per_song else batch)
        (val,) = validation_scores([model], split, 32, normalize, new_monitor)
        test = score_test_split(model, split, batch, normalize, task_cfg, transform, TrackMerger(keys, labels))
        with torch.no_grad():
            clip_logits = model(normalize(split["feats"], labels)[0])
        for p in range(3):                                          # MARBLE's way, one probe at a time
            merged = transform(torch.stack([clip_logits[p, groups[k]].mean(0) for k in sorted(groups)]))
            merged_labels = torch.stack([labels[groups[k][0]] for k in sorted(groups)])
            if per_song:
                expected = metric_score(metric_cfg, merged, merged_labels)
            else:
                preds = transform(clip_logits[p])
                expected = sum(metric_score(metric_cfg, preds[s:s + batch], labels[s:s + batch])
                               * len(labels[s:s + batch]) for s in range(0, len(labels), batch)) / len(labels)
            assert math.isclose(float(val[p]), expected, rel_tol=1e-5, abs_tol=1e-5), (config.name, p)
            for name, cfg in task_cfg["model"]["init_args"]["metrics"]["test"].items():
                expected = metric_score(cfg, merged, merged_labels)
                assert math.isclose(test[p][name], expected, rel_tol=1e-5, abs_tol=1e-6), (config.name, p, name)


def test_scores_match_marble_frame_level() -> None:
    """
    Frame-level test metrics equal MARBLE's test step: chord accuracy logged on each test batch (BaseTask) and
    averaged over batches; beat and downbeat F-measure after madmom's DBN, accumulated over the split.
    """
    gen = torch.Generator().manual_seed(6)
    num_layers, in_dim, n_probes = 3, 8, 2
    layer, standardize = torch.tensor([1, -1]), torch.tensor([False, True])

    task_cfg = load_yaml(CHORD_CONFIG)
    batch, segments, frames = task_cfg["data"]["init_args"]["batch_size"], 20, 6
    feats = torch.randn(segments, num_layers, frames, in_dim, generator=gen)
    labels = torch.randint(-1, 25, (segments, frames), generator=gen)
    split = {"feats": feats, "labels": labels, **_frame_stats(feats)}
    mean, std = zscore_stats(split, True, "cpu")
    normalize = partial(normalize_data, mean=mean, std=std)
    model = StackedProbes(layer, standardize, torch.zeros(n_probes), num_layers, in_dim, (16,), 25,
                          torch.nn.ReLU()).eval()
    scores = score_test_split(model, split, batch, normalize, task_cfg, identity, None)
    with torch.no_grad():
        logits = model(normalize(feats, labels)[0]).view(n_probes, segments, frames, 25)
    for p in range(n_probes):
        metric = instantiate_from_config(task_cfg["model"]["init_args"]["metrics"]["test"]["acc"])
        expected = sum(float(metric(logits[p, s:s + batch], labels[s:s + batch])) * len(labels[s:s + batch])
                       for s in range(0, segments, batch)) / segments
        assert scores[p] == {"acc": scores[p]["acc"]} and math.isclose(scores[p]["acc"], expected, rel_tol=1e-9)

    task_cfg = load_yaml(BEAT_CONFIG)
    task_args, batch, segments = task_cfg["model"]["init_args"], 2, 3
    fps = task_args["fps"]
    frames = 4 * fps                                                  # 4-second segments
    feats = torch.randn(segments, num_layers, frames, in_dim, generator=gen)
    labels = torch.zeros(segments, frames, 2)
    labels[:, ::fps // 2, 0] = 1                                      # a beat every half second ...
    labels[:, ::2 * fps, 1] = 1                                       # ... a downbeat every 4 beats
    split = {"feats": feats, "labels": labels, **_frame_stats(feats)}
    mean, std = zscore_stats(split, True, "cpu")
    normalize = partial(normalize_data, mean=mean, std=std)
    model = StackedProbes(layer, standardize, torch.zeros(n_probes), num_layers, in_dim, (16,), 3,
                          torch.nn.ReLU()).eval()
    scores = score_test_split(model, split, batch, normalize, task_cfg, torch.sigmoid, None)
    with torch.no_grad():
        logits = model(normalize(feats, labels)[0]).view(n_probes, segments, frames, 3)
    dbn = DBNBeatTrackingProcessor(fps=fps)
    for p in range(n_probes):                                         # MARBLE's test_step, segment by segment
        for name, head in (("beat_f1", 0), ("downbeat_f1", 1)):
            metric = instantiate_from_config(task_args["metrics"]["test"][name])
            for b in range(segments):
                est = dbn(torch.sigmoid(logits[p, b, :, head]).numpy())
                metric.update(torch.from_numpy(times_to_mask(est, frames, fps))[None], labels[b:b + 1, :, head])
            assert math.isclose(scores[p][name], float(metric.compute()), rel_tol=1e-9), (p, name)
        assert set(scores[p]) == {"beat_f1", "downbeat_f1"}


def test_validate_per_song_matches_marble() -> None:
    """
    VALIDATE_PER_SONG lists exactly the task classes (of MARBLE configs the grid search supports) that average
    each song's segments in their own on_validation_epoch_end; the others validate per segment with BaseTask's.
    """
    tasks = set()
    for config in ROOT.glob("configs/probe.*.yaml"):
        model_cfg = load_yaml(config)["model"]
        losses = model_cfg["init_args"].get("losses") or []
        if len(losses) == 1 and losses[0]["class_path"] in LOSSES:
            tasks.add(model_cfg["class_path"])
    assert VALIDATE_PER_SONG <= tasks
    for path in sorted(tasks):
        cls = get_obj_from_str(path)
        own_hook = any("on_validation_epoch_end" in vars(c) for c in cls.__mro__[:cls.__mro__.index(BaseTask)])
        assert own_hook == (path in VALIDATE_PER_SONG), path


def test_grid_expansion() -> None:
    settings = get_all_probe_settings(load_yaml(GRID)["grid"], num_layers=25)
    assert len(settings) == 26 * 144
    assert all(s["dropout"] == 0 for s in settings if not s["hidden_layers"])
    assert sorted(len(g) for g in group_batchable_settings(settings)) == [468, 468, 1404, 1404]
    per_stack = load_yaml(GRID)["training"]["frame_probes_per_stack"]                    # frame-level tasks
    groups = group_batchable_settings(settings, per_stack)
    assert sorted(i for g in groups for i in g) == list(range(len(settings)))
    assert all(len(g) <= per_stack and len({(settings[i]["hidden_layers"], settings[i]["batch_size"]) for i in g}) == 1
               for g in groups)
    assert len(groups) == 2 * math.ceil(468 / per_stack) + 2 * math.ceil(1404 / per_stack)


def test_merge_cfg() -> None:
    grid_search_cfg = load_yaml(GRID)
    assert merge_cfg(grid_search_cfg, load_yaml(GS_CONFIG)) == {
        "seed": 1234, "precision": "bf16", "max_epochs": 100, "activation": "torch.nn.ReLU",
        "frame_probes_per_stack": 128, "frame_micro_batch_size": 32,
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
    beat = merge_cfg(grid_search_cfg, load_yaml(BEAT_CONFIG))
    assert (beat["out_dim"], beat["monitor"]) == (3, "val/beat_f1")


def test_extract_per_frame(tmp_path: Path) -> None:
    """
    extract_split keeps every frame in bf16 on disk (read back by load_split), crops labels to the encoder's frames,
    stores frame sums for z-scoring, stacks beat-tracking dict labels, and refuses a larger frame mismatch;
    without frames_path it averages every layer over time.
    """
    gen = torch.Generator().manual_seed(4)
    n, num_layers, frames, in_dim = 10, 3, 7, 5

    class Encoder(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> tuple:                  # fake audio [B, T * H] -> L layers [B, T, H]
            return tuple(x.view(len(x), frames, in_dim) * (l + 1) for l in range(num_layers))

    audio = torch.randn(n, frames * in_dim, generator=gen)
    beats = (torch.rand(n, frames + 2, generator=gen) < 0.3).float()  # 2 label frames more than the encoder's
    dataset = [(audio[i], {"beat": beats[i], "downbeat": beats[i] / 2, "tempo": torch.tensor(120.0)}, f"k{i // 2}")
               for i in range(n)]
    data = extract_split(Encoder(), dataset, 4, 0, frames_path=tmp_path / "train.npy", device="cpu")
    torch.save(data, tmp_path / "train.pt")
    loaded = load_split(str(tmp_path), "train")
    expected = torch.stack([audio.view(n, frames, in_dim) * (l + 1) for l in range(num_layers)], dim=1).bfloat16()
    assert torch.equal(loaded["feats"], expected)
    assert torch.equal(loaded["labels"], torch.stack([beats[:, :frames], beats[:, :frames] / 2], dim=-1))
    assert loaded["keys"] == [f"k{i // 2}" for i in range(n)]
    for key, value in _frame_stats(expected).items():
        assert torch.allclose(loaded[key], value), key

    averaged = extract_split(Encoder(), [(a, y, k) for a, (_, y, k) in zip(audio, dataset)], 4, 0, device="cpu")
    assert torch.allclose(averaged["feats"], expected.float().mean(dim=2), atol=0.05)   # bf16 vs float32 frames
    long_labels = [(a, torch.zeros(frames + 6), k) for a, _, k in dataset]
    try:
        extract_split(Encoder(), long_labels, 4, 0, frames_path=tmp_path / "long.npy", device="cpu")
    except ValueError:
        pass
    else:
        raise AssertionError("a frame mismatch beyond MARBLE's tolerance must be refused")


def _write_clip_cache(features: Path, gen: torch.Generator, track_labels: callable) -> None:
    """Synthetic time-averaged features [N, 3, 8], 4 clips per track, with some signal in the first dims."""
    for split, tracks in (("train", 12), ("val", 6), ("test", 6)):
        labels = track_labels(tracks, gen).repeat_interleave(4, dim=0)
        feats = torch.randn(len(labels), 3, 8, generator=gen)
        signal = labels.reshape(len(labels), -1).float()[:, :8]
        feats[:, :, :signal.shape[1]] += signal[:, None]
        torch.save({"feats": feats, "labels": labels, "keys": [f"{split}{i // 4}" for i in range(len(labels))]},
                   features / f"{split}.pt")


def _write_chord_cache(features: Path, gen: torch.Generator) -> None:
    """Synthetic per-frame features [N, 3, 10, 8] (bf16 on disk) and chord labels with ignored frames."""
    for split, segments in (("train", 24), ("val", 12), ("test", 12)):
        labels = torch.randint(-1, 25, (segments, 10), generator=gen)
        feats = torch.randn(segments, 3, 10, 8, generator=gen)
        feats[..., 0] += labels[:, None].float() / 10                 # some signal in the first dim
        feats = feats.bfloat16()
        np.save(features / f"{split}.npy", feats.view(torch.int16).numpy())
        torch.save({"labels": labels, "keys": [f"{split}{i // 2}" for i in range(segments)], **_frame_stats(feats)},
                   features / f"{split}.pt")


def _run_end_to_end(tmp_path: Path, config: Path, write_cache: callable, batch_sizes: list,
                    frame_training: dict | None = None) -> None:
    """
    Write synthetic cached features for a task, run marble.grid_search.run on them, and check the report.
    Input:
        tmp_path: empty folder
        config: MARBLE probe config of the task
        write_cache: function (features folder, generator) writing {split}.pt (and .npy for frame-level tasks)
        batch_sizes: grid batch sizes
        frame_training: frame-level training settings replacing the grid file's, e.g. {"frame_probes_per_stack": 3}
    """
    num_layers = 3
    features = tmp_path / "features"
    features.mkdir()
    write_cache(features, torch.Generator().manual_seed(0))
    (features / "meta.json").write_text("{}")
    cfg = load_yaml(config)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    grid = {"layer": ["each", "weighted_sum"], "standardize": [False, True], "hidden_layers": [[], [16]],
            "batch_size": batch_sizes, "lr": [1e-3], "dropout": [0.5], "weight_decay": [0.0]}
    training = {**load_yaml(GRID)["training"], "max_epochs": 3, **(frame_training or {})}
    (tmp_path / "grid.yaml").write_text(yaml.safe_dump({"grid": grid, "training": training}))
    out = tmp_path / "results"
    subprocess.run([sys.executable, "-m", "marble.grid_search.run", "-c", str(tmp_path / "config.yaml"),
                    "--grid", str(tmp_path / "grid.yaml"), "--cache_dir", str(features), "--out", str(out)],
                   cwd=ROOT, check=True)
    report = json.loads((out / "results.json").read_text())
    probes = report["probes"]
    assert len(probes) == (num_layers + 1) * 2 * 2 * len(batch_sizes)
    assert all("test" not in p for p in probes)
    test_metrics = set(cfg["model"]["init_args"]["metrics"]["test"])
    for protocol in ("best_epoch", "last_epoch"):
        winners = report["winners"][protocol]
        assert set(winners) == {"all", "layer_0", "layer_1", "layer_2", "layer_weighted_sum"}
        assert winners["all"]["val"][protocol] == max(p["val"][protocol] for p in probes)
        assert all(set(w["test"]) == test_metrics for w in winners.values())
        assert all(math.isfinite(v) for w in winners.values() for v in w["test"].values())
    curves = torch.load(out / "curves.pt")["val_curve"]
    assert curves.shape == (len(probes), 3)
    for i, p in enumerate(probes):                      # last epoch = the probe's own final epoch, NaN after it
        assert p["val"]["last_epoch"] == curves[i, p["epochs"] - 1].item()
        assert curves[i, p["epochs"]:].isnan().all()


def test_run_end_to_end(tmp_path: Path) -> None:
    cases = {"GS": (GS_CONFIG, lambda n, gen: torch.randint(24, (n,), generator=gen)),
             "MTT": (MTT_CONFIG, lambda n, gen: (torch.rand(n, 50, generator=gen) < 0.3).int()),
             "EMO": (EMO_CONFIG, lambda n, gen: torch.randn(n, 2, generator=gen))}
    for name, (config, track_labels) in cases.items():
        (tmp_path / name).mkdir()
        _run_end_to_end(tmp_path / name, config, lambda f, g: _write_clip_cache(f, g, track_labels), [16])
    # Per frame; 3 probes per stack: 12 stacks of 2-3 probes; 24 segments read 8 at a time: batches of 16 from 2 reads
    (tmp_path / "Chords1217").mkdir()
    _run_end_to_end(tmp_path / "Chords1217", CHORD_CONFIG, _write_chord_cache, [8, 16],
                    {"frame_probes_per_stack": 3, "frame_micro_batch_size": 8})


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            with tempfile.TemporaryDirectory() as tmp:
                kwargs = {"tmp_path": Path(tmp)} if "tmp_path" in inspect.signature(fn).parameters else {}
                fn(**kwargs)
            print(f"passed {name}", flush=True)
