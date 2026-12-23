"""
Many MARBLE probe heads trained at once on cached features. Every parameter carries a leading probe
dimension P, and each probe has its own layer choice, standardisation, dropout, learning rate and weight decay.

Probe by probe, a stack reproduces what MARBLE trains for one setting, on rows of cached features:
    clip-level tasks, one row per segment (time-averaged): LayerSelector([layer]) or LayerWeightedSum -> TimeAvgPool
        -> MLPDecoder;
    frame-level tasks, one row per frame: LayerSelector([layer]) or LayerWeightedSum -> MLPDecoderKeepTime
        (the same MLP on every frame);
optimised with torch Adam, torch ReduceLROnPlateau and Lightning EarlyStopping (mode "max").
Probes never share numbers: each probe's loss reaches only its own parameters, and every optimiser and schedule
update is elementwise with per-probe values. Settings that change array shapes (hidden layers, batch size) are
shared within a stack.
"""
import itertools
import math
from dataclasses import dataclass
from typing import Callable, Iterable

import torch
import torch.nn.functional as F
from torch import nn


def uniform(shape: tuple, fan_in: int) -> torch.Tensor:
    """
    PyTorch's default nn.Linear / nn.Conv1d initialisation, for weights and biases alike.
    Input:
        shape: tensor shape
        fan_in: inputs per output unit
    Output:
        tensor drawn from U(-1/sqrt(fan_in), 1/sqrt(fan_in))
    """
    bound = 1 / math.sqrt(fan_in)
    return torch.empty(shape).uniform_(-bound, bound)


def dropout(x: torch.Tensor, rates: list[float]) -> torch.Tensor:
    """
    nn.Dropout with its own drop probability for each probe. PyTorch's dropout takes one probability, so the probes are
    cut into blocks of neighbours with the same rate, one call per block (2-3 blocks in most frame-level groups of the
    full grid; up to 44 when the rate changes every 3 probes, as in a grid with an explicit layer list).
    Input:
        x: [P, R, D]
        rates: P drop probabilities, each in [0, 1)
    Output:
        [P, R, D]: each value of probe p zeroed with probability rates[p], the rest scaled by 1 / (1 - rates[p])
    Example:
        rates [0.25, 0.25, 0.25, 0.5, 0.5]: F.dropout(x[0:3], 0.25) and F.dropout(x[3:5], 0.5), joined again
    """
    sizes, block_rates = [], []
    for rate, same_rate in itertools.groupby(rates):        # groups neighbouring equal rates: (0.25, 3 items), (0.5, 2)
        sizes.append(len(list(same_rate)))
        block_rates.append(rate)
    # x.split, not x[start:end]: one backward step for all blocks (each slice would build its own full-size gradient)
    blocks = [F.dropout(block, rate) for block, rate in zip(x.split(sizes), block_rates)]
    return blocks[0] if len(blocks) == 1 else torch.cat(blocks)   # one block: no copy needed


class StackedProbes(nn.Module):
    """P probe heads of one shape: layer choice (or learned weighted sum), then MARBLE's MLPDecoder."""

    def __init__(self, layer: torch.Tensor, standardize: torch.Tensor, drop: torch.Tensor, num_layers: int,
                 in_dim: int, hidden_layers: tuple, out_dim: int, activation: nn.Module,
                 autocast_dtype: torch.dtype | None = None):
        """
        Input:
            layer: [P] long - encoder layer each probe reads; -1 = LayerWeightedSum over all layers
            standardize: [P] bool - read z-scored features instead of raw ones
            drop: [P] float - MLPDecoder dropout after each hidden layer
            num_layers, in_dim: L and H of the cached features
            hidden_layers: hidden sizes ([] = linear probe), shared by the stack
            out_dim: number of outputs
            activation: module applied after each hidden layer (the config's activation_fn)
            autocast_dtype: torch.bfloat16 for MARBLE's `precision: bf16` (forward runs under autocast),
                            None for full precision
        """
        super().__init__()
        num_probes = len(layer)
        self.register_buffer("layer", layer)
        self.register_buffer("standardize", standardize.long())                  # 0 raw, 1 z-scored: x's first axis
        self.register_buffer("single_layer_probes", torch.nonzero(layer >= 0).squeeze(1))                # positions
        self.register_buffer("weighted_sum_raw", torch.nonzero((layer < 0) & ~standardize).squeeze(1))   # positions
        self.register_buffer("weighted_sum_zscored", torch.nonzero((layer < 0) & standardize).squeeze(1))
        self.drop_rates = drop.tolist()
        # LayerWeightedSum is Conv1d(L, 1, kernel_size=1): one weight per layer and a bias. Every probe gets a row, so
        # every parameter has P rows; only weighted-sum probes use theirs, the others never affect the output.
        self.mix_weight = nn.Parameter(uniform((num_probes, num_layers), num_layers))
        self.mix_bias = nn.Parameter(uniform((num_probes,), num_layers))
        dims = [in_dim, *hidden_layers, out_dim]
        self.weights = nn.ParameterList([nn.Parameter(uniform((num_probes, a, b), a)) for a, b in zip(dims, dims[1:])])
        self.biases = nn.ParameterList([nn.Parameter(uniform((num_probes, 1, b), a)) for a, b in zip(dims, dims[1:])])
        self.activation = activation
        self.autocast_dtype = autocast_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Every probe on the same rows.
        Input:
            x: [2, R, L, H] - raw (0) and z-scored (1) features; R rows (segments, or frames), L encoder layers,
               H hidden size
        Output:
            [P, R, out_dim] logits (dropout only in training mode)
        """
        single = self.single_layer_probes
        with torch.autocast(x.device.type, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None):
            if len(single) == len(self.layer):      # no weighted-sum probe: each probe's input in one gather
                h = x[self.standardize, :, self.layer]                                     # LayerSelector, [P, R, H]
            else:
                h = x.new_empty(len(self.layer), x.shape[1], x.shape[-1])            # [P, R, H]: each probe's input
                h[single] = x[self.standardize[single], :, self.layer[single]]                       # LayerSelector
                for s, mixed in enumerate((self.weighted_sum_raw, self.weighted_sum_zscored)):     # LayerWeightedSum
                    if len(mixed):          # only then is h's gradient needed (to learn the layer weights)
                        h[mixed] = (torch.einsum("rlh,pl->prh", x[s], self.mix_weight[mixed])
                                    + self.mix_bias[mixed, None, None]).to(h.dtype)
            # MARBLE's MLPDecoder: (Linear -> activation -> Dropout) per hidden layer, then Linear to the logits.
            # With d = [H, *hidden_layers, out_dim]: weights[i] [P, d[i], d[i+1]], biases[i] [P, 1, d[i+1]].
            for i, (w, b) in enumerate(zip(self.weights, self.biases)):
                h = torch.baddbmm(b, h, w)          # per probe h[p] @ w[p] + b[p]: [P, R, d[i]] -> [P, R, d[i+1]]
                if i < len(self.weights) - 1:       # a hidden layer (every Linear but the last)
                    h = self.activation(h)          # e.g. ReLU, [P, R, d[i+1]]
                    if self.training:               # only in training mode (model.train()), off for evaluation
                        h = dropout(h, self.drop_rates)   # each probe with its own rate
        return h                                    # [P, R, out_dim] logits (bf16 under autocast)


def adam_update(p: torch.Tensor, grad: torch.Tensor, m: torch.Tensor, v: torch.Tensor, lr: torch.Tensor,
                weight_decay: torch.Tensor, t: torch.Tensor, b1: float, b2: float, eps: float) -> None:
    """
    One torch.optim.Adam step (L2 weight decay added to the gradient) on one stacked parameter, in place.
    Input:
        p, grad, m, v: [P, ...] the parameter, its gradient, and Adam's first and second moments; p, m, v are updated
        lr, weight_decay: [P, 1, ...] each probe's learning rate (0 for a stopped probe) and weight decay
        t: 0-d float64 tensor, the step number (from 1), on p's device: a new step needs no recompiling
        b1, b2, eps: Adam's betas and eps
    """
    g = grad + weight_decay * p
    m.mul_(b1).add_(g, alpha=1 - b1)
    v.mul_(b2).addcmul_(g, g, value=1 - b2)
    p.sub_(lr / (1 - b1 ** t) * m / (v.sqrt() / (1 - b2 ** t).sqrt() + eps))


# On the GPU: one kernel that reads p, grad, m and v once and writes p, m and v once, instead of a pass per operation
# (about 12); Adam was two thirds of the GPU time of a clip-level grid. Compiled at its first call.
adam_update_gpu = torch.compile(adam_update, dynamic=True)


class StackedAdam:
    """torch.optim.Adam (L2 `weight_decay` added to the gradient) with one learning rate and weight decay per probe."""

    def __init__(self, model: StackedProbes, lr: torch.Tensor, weight_decay: torch.Tensor,
                 betas: tuple = (0.9, 0.999), eps: float = 1e-8):
        """
        Input:
            model: StackedProbes
            lr, weight_decay: [P] float64 - per-probe values (lr is changed in place by StackedPlateau)
            betas, eps: Adam's, torch defaults
        """
        self.params = [*model.weights, *model.biases, model.mix_weight, model.mix_bias]   # each: row p = probe p
        self.lr, self.weight_decay = lr, weight_decay
        self.betas, self.eps = betas, eps
        self.t = torch.zeros((), dtype=torch.float64, device=lr.device)          # steps taken
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self, active: torch.Tensor) -> None:
        """
        One Adam step for every probe; inactive probes keep their parameters.
        Input:
            active: [P] bool
        """
        self.t += 1
        lr = self.lr * active
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            per_probe = lambda values: values.to(p.dtype).view(-1, *[1] * (p.dim() - 1))   # [P] -> [P, 1, ...]
            update = adam_update_gpu if p.is_cuda else adam_update
            # p.detach(): p's memory as a plain tensor; torch.compile fixes the sizes of nn.Parameter inputs, so each
            # new probe count would compile again
            update(p.detach(), p.grad, m, v, per_probe(lr), per_probe(self.weight_decay), self.t, *self.betas,
                   self.eps)


class StackedPlateau:
    """torch ReduceLROnPlateau in mode "max", one state per probe, acting on StackedAdam's learning rates."""

    def __init__(self, opt: StackedAdam, factor: float, patience: int, threshold: float, threshold_mode: str,
                 cooldown: int, min_lr: float, eps: float):
        """
        Input:
            opt: StackedAdam
            factor, patience, threshold, threshold_mode, cooldown, min_lr, eps: as torch ReduceLROnPlateau
        """
        self.opt, self.factor, self.patience, self.threshold = opt, factor, patience, threshold
        self.rel, self.cooldown, self.min_lr, self.eps = threshold_mode == "rel", cooldown, min_lr, eps
        n = len(opt.lr)
        self.best = torch.full((n,), -math.inf, dtype=torch.float64, device=opt.lr.device)
        self.bad = torch.zeros(n, dtype=torch.long, device=opt.lr.device)
        self.cool = torch.zeros(n, dtype=torch.long, device=opt.lr.device)

    def step(self, score: torch.Tensor) -> None:
        """
        Input:
            score: [P] float64 - this epoch's validation score of each probe
        """
        better = score > (self.best * (1 + self.threshold) if self.rel else self.best + self.threshold)
        self.best = torch.where(better, score, self.best)
        self.bad = torch.where(better, 0, self.bad + 1)
        cooling = self.cool > 0
        self.cool = torch.where(cooling, self.cool - 1, self.cool)
        self.bad = torch.where(cooling, 0, self.bad)
        reduce = self.bad > self.patience
        new_lr = torch.clamp(self.opt.lr * self.factor, min=self.min_lr)
        self.opt.lr = torch.where(reduce & (self.opt.lr - new_lr > self.eps), new_lr, self.opt.lr)
        self.cool = torch.where(reduce, self.cooldown, self.cool)
        self.bad = torch.where(reduce, 0, self.bad)


class StackedEarlyStop:
    """Lightning EarlyStopping in mode "max", one state per probe."""

    def __init__(self, n: int, patience: int, min_delta: float, device: torch.device):
        """
        Input:
            n: number of probes P
            patience, min_delta: as Lightning EarlyStopping
            device: where the states live
        """
        self.patience, self.min_delta = patience, min_delta
        self.best = torch.full((n,), -math.inf, dtype=torch.float64, device=device)
        self.wait = torch.zeros(n, dtype=torch.long, device=device)
        self.stopped = torch.zeros(n, dtype=torch.bool, device=device)

    def step(self, score: torch.Tensor) -> torch.Tensor:
        """
        Input:
            score: [P] float64 - this epoch's validation score of each probe
        Output:
            [P] bool - probes still training
        """
        improved = score - self.min_delta > self.best
        self.best = torch.where(improved, score, self.best)
        self.wait = torch.where(improved, 0, self.wait + 1)
        self.stopped |= (self.wait >= self.patience) | ~torch.isfinite(score)
        return ~self.stopped


@dataclass
class ProbeGroup:
    """One stack of probes, with its optimiser, learning-rate schedule, early stopping and batch size."""
    model: StackedProbes
    optimizer: StackedAdam
    plateau: StackedPlateau
    early_stop: StackedEarlyStop
    batch_size: int


def train_stacks(stacks: list[ProbeGroup], epoch_batches: Callable[[int], Iterable], normalize: Callable,
                 loss_fn: Callable, evaluate: Callable, max_epochs: int,
                 micro_batch_size: int | None = None) -> list[dict]:
    """
    Train stacks with MARBLE's loop, reading the training data once per epoch for all of them: every epoch draws
    one random order of the training segments, shared by every probe, and reads it in chunks of the largest batch
    size, or of micro_batch_size segments. A stack whose batch size is at most a chunk takes consecutive slices of
    each chunk. A larger batch is made of consecutive chunks: their gradients add up before the optimizer step, each
    weighted by its share of the batch's segments, as MARBLE's accumulate_grad_batches does. Either way a stack
    trains on exactly the batches of its own size in that order. After each epoch the validation score of each probe
    updates its best epoch, learning-rate schedule and early stopping. Stopped probes keep their parameters while the
    others continue.
    Input:
        stacks: the stacks
        epoch_batches: function (chunk size) -> iterable of (feats, labels) chunks of segments in a new random order
        normalize: function (feats, labels) -> (x [2, R, L, H], y [R, ...]) on the device, raw and z-scored
            features (run.normalize_data)
        loss_fn: (logits [P, R, C], y [R, ...]) -> [P] mean loss of each probe
        evaluate: function (list of models) -> list of [P] float64 validation scores, one per model
        max_epochs: MARBLE's trainer.max_epochs
        micro_batch_size: segments per read and per forward pass, to bound memory (frame-level tasks); None = the
            largest batch size. Every batch size must be a multiple or a divisor of it
    Output:
        one dict per stack, row p for probe p:
            best_val:    [P] float64, best validation score (monitor; see VALIDATE_PER_SONG) over its epochs
            best_epoch:  [P] long, the epoch (from 0) of that score
            last_val:    [P] float64, validation score at the probe's last epoch (epochs - 1)
            epochs:      [P] long, epochs the probe trained before it stopped
            stopped:     [P] bool, True if early stopping ended it (no improvement for `patience` epochs, or a
                         non-finite score), False if it reached max_epochs
            val_curve:   [P, max_epochs] float64, validation score after each of the probe's epochs, NaN after its last
            best_params: {parameter name: [P, ...]}, each probe's parameters at its best epoch
            last_params: {parameter name: [P, ...]}, each probe's parameters at its last epoch, the weights MARBLE
                         tests (LoadLatestCheckpointCallback)
    Example:
        GiantSteps, our encoder, JukeMIR grid: 4 stacks (linear / MLP[512] x batch 64 / 256), P = 468 or 1404, read
        in chunks of 256 segments; GTZAN beat tracking: the same batch sizes, read in chunks of 32 segments
    """
    chunk = micro_batch_size or max(stack.batch_size for stack in stacks)
    if any(max(chunk, stack.batch_size) % min(chunk, stack.batch_size) for stack in stacks):
        raise ValueError(f"every batch size must be a multiple or a divisor of the chunk size {chunk}")
    records = []
    for stack in stacks:
        n, device = len(stack.optimizer.lr), stack.optimizer.lr.device
        records.append({
            "best_val": torch.full((n,), -math.inf, dtype=torch.float64, device=device),
            "best_epoch": torch.full((n,), -1, dtype=torch.long, device=device),
            "epochs": torch.zeros(n, dtype=torch.long, device=device),
            "active": torch.ones(n, dtype=torch.bool, device=device),
            "val_curve": torch.full((n, max_epochs), math.nan, dtype=torch.float64, device=device),
            "best_params": {name: p.detach().clone() for name, p in stack.model.named_parameters()},
        })
    for epoch in range(max_epochs):
        live = [k for k, record in enumerate(records) if record["active"].any()]
        if not live:
            break
        for k in live:
            stacks[k].model.train()
        piece_size = {k: min(stacks[k].batch_size, chunk) for k in live}      # segments per forward pass
        seen = dict.fromkeys(live, 0)                                           # segments of the batch so far
        for feats, labels in epoch_batches(chunk):
            for size in sorted(set(piece_size.values())):
                for start in range(0, len(labels), size):
                    x, y = normalize(feats[start:start + size], labels[start:start + size])
                    n = len(labels[start:start + size])
                    for k in live:
                        if piece_size[k] == size:
                            batch_size = stacks[k].batch_size
                            if not seen[k]:
                                stacks[k].model.zero_grad(set_to_none=True)
                            loss = loss_fn(stacks[k].model(x).float(), y).sum()   # sum: each probe its own gradient
                            (loss if batch_size <= chunk else loss * (n / batch_size)).backward()
                            seen[k] += n
                            if batch_size <= chunk or seen[k] == batch_size:
                                stacks[k].optimizer.step(records[k]["active"])
                                seen[k] = 0
        for k in live:                               # the epoch's last batch, short: its mean over the segments seen
            if seen[k]:
                for p in stacks[k].model.parameters():
                    if p.grad is not None:
                        p.grad *= stacks[k].batch_size / seen[k]
                stacks[k].optimizer.step(records[k]["active"])
        vals = evaluate([stacks[k].model for k in live])
        for k, val in zip(live, vals):
            stack, record = stacks[k], records[k]
            record["epochs"] += record["active"]
            improved = (val > record["best_val"]) & record["active"]                  # stopped probes are frozen
            record["best_val"] = torch.where(improved, val, record["best_val"])
            record["best_epoch"] = torch.where(improved, epoch, record["best_epoch"])
            for name, p in stack.model.named_parameters():
                best = record["best_params"][name]
                best.copy_(torch.where(improved.view(-1, *[1] * (p.dim() - 1)), p.detach(), best))
            record["val_curve"][:, epoch] = torch.where(record["active"], val, math.nan)   # probes trained this epoch
            stack.plateau.step(val)
            record["active"] = stack.early_stop.step(val)
            record["last_val"] = val                    # stopped probes are frozen: their last epoch's score
    for stack, record in zip(stacks, records):
        del record["active"]
        record["stopped"] = stack.early_stop.stopped.clone()
        record["last_params"] = {name: p.detach() for name, p in stack.model.named_parameters()}
    return records
