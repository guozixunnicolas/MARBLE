"""
Scoring for grid search, kept identical to MARBLE's probe tasks: clip logits are averaged per track (as in
MARBLE's on_test_epoch_end), transformed as MARBLE does before its metrics (sigmoid for multi-label tasks), and
scored with the config's own metric classes. The monitored validation metric, needed for every probe every
epoch, is computed for all probes at once by an equivalent scorer, tested against the metric class.

LOSSES and MONITOR_METRICS, at the end of this file, list what the grid search knows about each loss and each
monitored metric. Supporting a new task type means adding its entries there (and to the tests).
"""
import math

import mir_eval
import numpy as np
import torch
from torchmetrics.functional.classification import multiclass_accuracy
from torchmetrics.functional.regression import r2_score

from marble.core.utils import instantiate_from_config
from marble.tasks.GS.probe import KeyWeightedScore


class TrackMerger: #TODO: improve naming
    """Average clip logits per track (MARBLE's track-level test aggregation)."""

    def __init__(self, keys: list, labels: torch.Tensor):
        """
        Input:
            keys: N track keys, one per clip (the dataset's `ori_uid` or path)
            labels: [N, ...] clip labels ([N] class, [N, C] multi-hot tags, [N, D] regression targets); every
                clip of a track must have the same label
        """
        _, track = np.unique(np.asarray(keys), return_inverse=True)
        self.track = torch.as_tensor(track, dtype=torch.long)                # [N] track of each clip
        self.counts = torch.bincount(self.track)                             # [T] clips per track
        self.labels = torch.zeros(len(self.counts), *labels.shape[1:], dtype=labels.dtype).index_copy_(
            0, self.track, labels)                                           # [T, ...]
        if not torch.equal(self.labels[self.track], labels):
            raise ValueError("clips of one track have different labels")

    def to(self, device: torch.device) -> "TrackMerger":
        """
        Input:
            device
        Output:
            self, with its tensors on device
        """
        for name in ("track", "counts", "labels"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def merge(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Input:
            logits: [P, N, C] clip logits of P probes
        Output:
            [P, T, C] mean clip logits per track
        """
        out = torch.zeros(logits.shape[0], len(self.counts), logits.shape[2], device=logits.device)
        return out.index_add_(1, self.track, logits) / self.counts[None, :, None]


# MARBLE task classes whose validation scores songs (the mean of each song's segment logits, in MTGMood's
# on_validation_epoch_end); every other task validates per segment (BaseTask._shared_step). Test scores are per
# song for every task.
VALIDATE_PER_SONG = {"marble.tasks.MTT.probe.ProbeAudioTask", "marble.tasks.MTGTop50.probe.ProbeAudioTask",
                     "marble.tasks.MTGGenre.probe.ProbeAudioTask", "marble.tasks.MTGInstrument.probe.ProbeAudioTask",
                     "marble.tasks.MTGMood.probe.ProbeAudioTask"}


def metric_score(metric_cfg: dict, preds: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Score predictions with a fresh instance of a config metric, as MARBLE's probe does.
    Input:
        metric_cfg: {"class_path", "init_args"} of one metric
        preds: [n, C], after the loss's transform (LOSSES); labels: [n, ...]
    Output:
        the metric's value
    """
    metric = instantiate_from_config(metric_cfg)
    metric.update(preds.cpu(), labels.cpu())
    return float(metric.compute())


def average_ranks(x: torch.Tensor) -> torch.Tensor:
    """
    Ranks along the last dimension, 1 = smallest; tied values share the mean of their ranks.
    Input:
        x: [..., n]
    Output:
        [..., n] float, same dtype as x
    Example:
        [0.3, 0.1, 0.3] -> [2.5, 1.0, 2.5]
    """
    sorted_x, order = x.sort(dim=-1)
    new_value = torch.ones_like(sorted_x, dtype=torch.bool)
    new_value[..., 1:] = sorted_x[..., 1:] != sorted_x[..., :-1]
    group = new_value.long().cumsum(dim=-1) - 1                           # tie group of each sorted position
    position = torch.arange(1, x.shape[-1] + 1, dtype=x.dtype, device=x.device).expand_as(sorted_x)
    total = torch.zeros_like(sorted_x).scatter_add_(-1, group, position)
    count = torch.zeros_like(sorted_x).scatter_add_(-1, group, torch.ones_like(position))
    mean_rank = (total / count.clamp(min=1)).gather(-1, group)            # [..., n] in sorted order
    return torch.empty_like(x).scatter_(-1, order, mean_rank)


def macro_auroc(preds: torch.Tensor, labels: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """
    torchmetrics AUROC(task="multilabel", average="macro") of every probe: per tag, the Mann-Whitney statistic
    (= trapezoidal ROC area, ties counted half), then the mean over tags. As torchmetrics does, a tag without
    positive or without negative tracks scores 0. A probe with NaN predictions scores NaN.
    Input:
        preds: [P, T, C] scores (probabilities); labels: [T, C] 0/1
        chunk: probes per step, bounds memory
    Output:
        [P] float64
    """
    pos = labels.T.bool()                                                 # [C, T]
    n_pos = pos.sum(dim=1).double()
    n_neg = pos.shape[1] - n_pos
    defined = (n_pos > 0) & (n_neg > 0)
    out = []
    for start in range(0, preds.shape[0], chunk):
        x = preds[start:start + chunk].double().transpose(1, 2)           # [p, C, T]
        rank_sum = (average_ranks(x) * pos).sum(dim=-1)                   # [p, C]
        auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        score = torch.where(defined, auc, torch.zeros_like(auc)).mean(dim=-1)
        out.append(score.masked_fill(x.isnan().flatten(1).any(dim=1), math.nan))
    return torch.cat(out)


def uniform_r2(preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    torchmetrics R2Score(multioutput="uniform_average") of every probe, as MARBLE computes it, in one torchmetrics
    call: every (probe, output) pair is its own column (raw_values), then the outputs are averaged per probe.
    Input:
        preds: [P, T, D]; labels: [T, D]
    Output:
        [P] float64
    """
    n_probes, n_tracks, n_outputs = preds.shape
    columns = preds.transpose(0, 1).reshape(n_tracks, n_probes * n_outputs)     # column p * D + d
    raw = r2_score(columns, labels.repeat(1, n_probes), multioutput="raw_values")   # [P * D]
    return raw.view(n_probes, n_outputs).double().mean(dim=-1)


def accuracy(preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    torchmetrics Accuracy(task="multiclass") of every probe, as MARBLE computes it (the class's defaults: micro
    average, top 1), in one torchmetrics call: the probes are its sample axis (samplewise). A probe with NaN
    predictions scores NaN.
    Input:
        preds: [P, T, C] logits; labels: [T] class indices
    Output:
        [P] float64
    """
    n_probes, n_tracks, n_classes = preds.shape
    score = multiclass_accuracy(preds.transpose(1, 2), labels.expand(n_probes, n_tracks), num_classes=n_classes,
                                average="micro", multidim_average="samplewise")              # [P]
    return score.double().masked_fill(preds.isnan().flatten(1).any(dim=1), math.nan)


def gs_key_score(preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    MARBLE's GS KeyWeightedScore of every probe: the mean over tracks of mir_eval's weighted key score between the
    highest-scoring key and the label (1 same key, 0.5 fifth, 0.3 relative, 0.2 parallel, else 0). As calling
    mir_eval per probe and track is slow, it is called once per (reference, estimate) pair of keys, then looked
    up. A probe with NaN predictions scores NaN.
    Input:
        preds: [P, T, 24] logits; labels: [T] key indices, in GS's label order (KeyWeightedScore.IDX2LABEL)
    Output:
        [P] float64
    """
    keys = KeyWeightedScore.IDX2LABEL                                     # e.g. {0: "C major", ...}
    table = torch.tensor([[mir_eval.key.weighted_score(keys[ref], keys[est]) for est in range(len(keys))]
                          for ref in range(len(keys))], dtype=torch.float64, device=preds.device)  # [ref, est]
    score = table[labels[None, :], preds.argmax(dim=-1)].mean(dim=-1)
    return score.masked_fill(preds.isnan().flatten(1).any(dim=1), math.nan)


def identity(x: torch.Tensor) -> torch.Tensor:
    """Return x unchanged (the output transform of tasks whose metrics take logits or values directly)."""
    return x


# Loss class_path -> how the targets are passed to it (class indices, or floats like the logits) and the
# transform MARBLE's probe applies to (track-merged) logits before its metrics. A loss not listed raises KeyError.
LOSSES = {
    "torch.nn.CrossEntropyLoss":  {"float_targets": False, "transform": identity},        # GS, GTZAN: class index
    "torch.nn.BCEWithLogitsLoss": {"float_targets": True,  "transform": torch.sigmoid},   # MTT, MTG: multi-hot tags
    "torch.nn.MSELoss":           {"float_targets": True,  "transform": identity},        # EMO: regression targets
}

# Monitored metric class_path -> the scorer that computes it for every probe at once, and the init_args MARBLE's
# configs give the metric. A config may set only these (to these values) and the number of classes or tags
# (SIZE_ARGS); settings it leaves out take the metric's defaults, which the scorer computes. Each scorer is tested
# against its metric class in tests/test_grid_search.py. A metric not listed raises KeyError.
MONITOR_METRICS = {
    "torchmetrics.Accuracy":                  {"scorer": accuracy,     "init_args": {"task": "multiclass"}},
    "marble.tasks.GS.probe.KeyWeightedScore": {"scorer": gs_key_score, "init_args": {}},
    "torchmetrics.AUROC":                     {"scorer": macro_auroc,
                                               "init_args": {"task": "multilabel", "average": "macro"}},
    "torchmetrics.R2Score":                   {"scorer": uniform_r2,   "init_args": {"multioutput": "uniform_average"}},
}
SIZE_ARGS = ("num_classes", "num_labels")              # the number of classes or tags; any value


def monitor_scorer(metric_cfg: dict) -> callable:
    """
    The MONITOR_METRICS scorer of the monitored validation metric, which scores every probe at once as the
    config's own metric class would. A config setting the scorer does not compute is refused.
    Input:
        metric_cfg: {"class_path", "init_args"} of the monitored metric
    Output:
        function (preds [P, T, C] after the loss's transform, labels [T, ...]) -> [P] float64
    """
    # e.g. MTT's val/auroc: metric = "torchmetrics.AUROC",
    #                       args = {"task": "multilabel", "num_labels": 50, "average": "macro"}
    metric, args = metric_cfg["class_path"], metric_cfg.get("init_args", {})
    entry = MONITOR_METRICS[metric]                                       # KeyError for an unsupported metric
    unsupported = {k: v for k, v in args.items() if k not in SIZE_ARGS and (k, v) not in entry["init_args"].items()}
    if unsupported:
        raise ValueError(f"the {metric} scorer computes {entry['init_args']}; the config also sets {unsupported}")
    return entry["scorer"]
