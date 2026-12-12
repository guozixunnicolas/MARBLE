"""
Many MARBLE probe heads trained at once on cached features. Every parameter carries a leading probe
dimension P, and each probe has its own layer choice, standardisation, dropout, learning rate and weight decay.

Probe by probe, a stack reproduces what MARBLE trains for one setting on time-averaged features:
    LayerSelector([layer]) or LayerWeightedSum -> TimeAvgPool -> MLPDecoder,
    optimised with torch Adam, torch ReduceLROnPlateau and Lightning EarlyStopping (mode "max").
Probes never share numbers: each probe's loss reaches only its own parameters, and every optimiser and schedule
update is elementwise with per-probe values. Settings that change array shapes (hidden layers, batch size) are
shared within a stack.
"""
import math
from typing import Callable

import torch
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


def dropout(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """
    nn.Dropout with one drop probability per probe.
    Input:
        x: [P, B, D]
        p: [P, 1, 1] drop probability of each probe, in [0, 1)
    Output:
        [P, B, D]: each value zeroed with probability p, the rest scaled by 1 / (1 - p)
    """
    return x * (torch.rand_like(x) >= p) / (1 - p)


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
        # [P, 1], so that per-probe values broadcast against each probe's [B] clips when indexing x
        self.register_buffer("layer", layer[:, None])
        self.register_buffer("standardize", standardize.long()[:, None])         # 0 raw, 1 z-scored: x's first axis
        self.register_buffer("single_layer_probes", torch.nonzero(layer >= 0).squeeze(1))   # positions
        self.register_buffer("weighted_sum_probes", torch.nonzero(layer < 0).squeeze(1))    # positions
        self.register_buffer("drop", drop.float().view(-1, 1, 1))
        # LayerWeightedSum is Conv1d(L, 1, kernel_size=1): one weight per layer and a bias. Every probe gets a row, so
        # every parameter has P rows; only weighted-sum probes use theirs, the others never affect the output.
        self.mix_weight = nn.Parameter(uniform((num_probes, num_layers), num_layers))
        self.mix_bias = nn.Parameter(uniform((num_probes,), num_layers))
        dims = [in_dim, *hidden_layers, out_dim]
        self.weights = nn.ParameterList([nn.Parameter(uniform((num_probes, a, b), a)) for a, b in zip(dims, dims[1:])])
        self.biases = nn.ParameterList([nn.Parameter(uniform((num_probes, 1, b), a)) for a, b in zip(dims, dims[1:])])
        self.activation = activation
        self.autocast_dtype = autocast_dtype

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [2, N, L, H] - raw (0) and z-scored (1), N: number of training data, L: encoder layers, H: hidden size
            idx: [P, B] - [Probe, Batch_size]
        Output:
            [P, B, out_dim] logits (dropout only in training mode)
        """
        if idx.dim() == 1:
            idx = idx.expand(len(self.layer), -1)
        single, mixed = self.single_layer_probes, self.weighted_sum_probes
        with torch.autocast(x.device.type, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None):
            h = x.new_empty(*idx.shape, x.shape[-1])                                 # [P, B, H]: each probe's input
            h[single] = x[self.standardize[single], idx[single], self.layer[single]]                 # LayerSelector
            h[mixed] = (torch.einsum("pblh,pl->pbh", x[self.standardize[mixed], idx[mixed]],
                                     self.mix_weight[mixed])
                        + self.mix_bias[mixed, None, None]).to(h.dtype)                          # LayerWeightedSum
            # MARBLE's MLPDecoder: (Linear -> activation -> Dropout) per hidden layer, then Linear to the logits.
            # With d = [H, *hidden_layers, out_dim]: weights[i] [P, d[i], d[i+1]], biases[i] [P, 1, d[i+1]].
            for i, (w, b) in enumerate(zip(self.weights, self.biases)):
                h = torch.baddbmm(b, h, w)          # per probe h[p] @ w[p] + b[p]: [P, B, d[i]] -> [P, B, d[i+1]]
                if i < len(self.weights) - 1:       # a hidden layer (every Linear but the last)
                    h = self.activation(h)          # e.g. ReLU, [P, B, d[i+1]]
                    if self.training:               # only in training mode (model.train()), off for evaluation
                        h = dropout(h, self.drop)   # each probe with its own rate, self.drop [P, 1, 1]
        return h                                    # [P, B, out_dim] logits (bf16 under autocast)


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
        self.betas, self.eps, self.t = betas, eps, 0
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
        b1, b2 = self.betas
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        lr = self.lr * active
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            per_probe = lambda t: t.to(p.dtype).view(-1, *[1] * (p.dim() - 1))      # [P] -> [P, 1, ...]
            g = p.grad + per_probe(self.weight_decay) * p
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            p.sub_(per_probe(lr) / c1 * m / (v.sqrt() / math.sqrt(c2) + self.eps))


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


@torch.no_grad()
def predict(model: StackedProbes, x: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """
    Logits of every probe on every clip of a split, without dropout.
    Input:
        model: StackedProbes in eval mode
        x: [2, N, L, H] features of the split
        chunk: clips per forward pass (memory)
    Output:
        [P, N, out_dim], in x's dtype
    """
    n = x.shape[1]
    out = []
    for start in range(0, n, chunk):
        idx = torch.arange(start, min(start + chunk, n), device=x.device)
        out.append(model(x, idx).to(x.dtype))
    return torch.cat(out, dim=1)


def train_stack(model: StackedProbes, opt: StackedAdam, plateau: StackedPlateau | None, stop: StackedEarlyStop,
                train_x: torch.Tensor, train_y: torch.Tensor, loss_fn: Callable, evaluate: Callable,
                batch_size: int, max_epochs: int) -> dict:
    """
    Train one stack with MARBLE's loop: each epoch every probe sees all training clips once, in its own random
    order; after each epoch the validation score updates, probe by probe, the best epoch, the learning-rate
    schedule and early stopping. Stopped probes keep their parameters while the others continue.
    Input:
        model, opt, plateau, stop: the stack, its optimiser, schedule (None = constant lr) and early stopping
        train_x: [2, N, L, H] training features (raw, z-scored); train_y: [N, ...] labels
        loss_fn: (logits [P, B, C], y [P, B, ...]) -> [P] mean loss of each probe
        evaluate: model -> (val score [P] float64, test track logits [P, T, C])
        batch_size: clips per optimiser step; max_epochs: MARBLE's trainer.max_epochs
    Output:
        dict of per-probe results, row p for probe p (T = test tracks, C = classes):
            best_val:         [P] float64, best validation score (monitor; see VALIDATE_PER_SONG) over its epochs
            best_epoch:       [P] long, the epoch (from 0) of that score
            best_test_logits: [P, T, C] test track logits (mean of clip logits) at the probe's best epoch
            last_val:         [P] float64, validation score at the probe's last epoch (epochs - 1)
            last_test_logits: [P, T, C] test track logits at the probe's last epoch, the weights MARBLE tests
                              (LoadLatestCheckpointCallback). Stopped probes are frozen, so the final evaluation
                              gives every probe its own last epoch
            epochs:           [P] long, epochs the probe trained before it stopped
            stopped:          [P] bool, True if early stopping ended it (no improvement for `patience` epochs, or
                              a non-finite score), False if it reached max_epochs
            val_curve:        [P, max_epochs] float64, validation score after each of the probe's epochs, NaN after
                              its last
    Example:
        GiantSteps, our encoder, group ((512,), 64): P = 1404, T = 604, C = 24
    """
    n_probes, n = len(opt.lr), train_x.shape[1]
    device = train_x.device
    best_val = torch.full((n_probes,), -math.inf, dtype=torch.float64, device=device)
    best_epoch = torch.full((n_probes,), -1, dtype=torch.long, device=device)
    epochs = torch.zeros(n_probes, dtype=torch.long, device=device)
    active = torch.ones(n_probes, dtype=torch.bool, device=device)
    val_curve = torch.full((n_probes, max_epochs), math.nan, dtype=torch.float64, device=device)
    best_test_logits = None
    for epoch in range(max_epochs):
        model.train()
        order = torch.rand(n_probes, n, device=device).argsort(dim=1)               # each probe's shuffle
        for start in range(0, n, batch_size):
            idx = order[:, start:start + batch_size]                                  # [P, B]
            logits = model(train_x, idx)
            loss = loss_fn(logits.float(), train_y[idx]).sum()                        # sum: each probe its own gradient
            model.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(active)
        epochs += active
        model.eval()
        val, test = evaluate(model)
        improved = val > best_val
        best_val = torch.where(improved, val, best_val)
        best_epoch = torch.where(improved, epoch, best_epoch)
        best_test_logits = (test if best_test_logits is None
                            else torch.where(improved[:, None, None], test, best_test_logits))
        val_curve[:, epoch] = torch.where(active, val, math.nan)                    # probes that trained this epoch
        if plateau is not None:
            plateau.step(val)
        active = stop.step(val)
        if not active.any():
            break
    return {
        "best_val": best_val, "best_epoch": best_epoch, "epochs": epochs, "stopped": stop.stopped.clone(),
        "val_curve": val_curve, "best_test_logits": best_test_logits,
        "last_val": val, "last_test_logits": test,       # final evaluation = each probe's last epoch
    }
