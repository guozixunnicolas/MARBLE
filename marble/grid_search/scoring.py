"""
Scoring for grid search, kept identical to MARBLE's probe tasks. Test: clip-level tasks average clip logits per
track (as in MARBLE's on_test_epoch_end), frame-level tasks score every frame; logits are transformed as MARBLE does
before its metrics (sigmoid for multi-label tasks, DBN decoding for beats) and scored with the config's own metric
classes. The monitored validation metric, needed for every probe every epoch, is computed for all probes at once
by an equivalent monitor, tested against the metric class.

LOSSES and MONITOR_METRICS, at the end of this file, list what the grid search knows about each loss and each
monitored metric. Supporting a new task type means adding its entries there (and to the tests).
"""
import math
from functools import partial

import mir_eval
import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.functional.classification import multiclass_accuracy
from torchmetrics.functional.regression import r2_score

from marble.core.utils import instantiate_from_config
from marble.grid_search.dbn import batched_dbn
from marble.tasks.GS.probe import KeyWeightedScore
from marble.tasks.GTZANBeatTracking.madmom.beats import DBNBeatTrackingProcessor
from marble.utils.utils import times_to_mask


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
        self.track = torch.as_tensor(track, dtype=torch.long, device=labels.device)   # [N] track of each clip
        self.counts = torch.bincount(self.track)                             # [T] clips per track
        self.labels = torch.zeros(len(self.counts), *labels.shape[1:], dtype=labels.dtype, device=labels.device).index_copy_(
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


class SegmentMonitor:
    """
    The monitored validation metric of a clip-level task for every probe of a stack, as MARBLE logs it. Segment
    logits are summed per song over the split (memory [P, songs, C], not [P, segments, C]), averaged and
    transformed as MARBLE does before its metrics, then scored by a MONITOR_METRICS scorer:
        per song (VALIDATE_PER_SONG): once, on song logits (mean of each song's segment logits);
        per segment: on each batch of MARBLE's batch size, averaged over batches weighted by batch size (MARBLE logs
            each batch's value; Lightning averages them). Equal to scoring all segments at once for averages over
            segments (accuracy, the GiantSteps key score), not for R2 (EMO).
    """

    def __init__(self, scorer: callable, transform: callable, merger: TrackMerger, batch_size: int | None):
        """
        Input:
            scorer: function (preds [P, n, C], labels [n, ...]) -> [P] float64
            transform: the loss's transform (LOSSES)
            merger: TrackMerger of the validation split (one key per segment for per-segment validation)
            batch_size: MARBLE's validation batch size; None = per song
        """
        self.scorer, self.transform, self.merger, self.batch_size = scorer, transform, merger, batch_size
        self.sums, self.seen = None, 0                                       # [P, songs, C] logit sums; segments so far

    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        """
        Input:
            logits: [P, B, C] of the next B segments, in split order; labels: their labels (unused: merger has them)
        """
        if self.sums is None:
            self.sums = logits.new_zeros(logits.shape[0], len(self.merger.counts), logits.shape[2])
        self.sums.index_add_(1, self.merger.track[self.seen:self.seen + logits.shape[1]], logits)
        self.seen += logits.shape[1]

    def compute(self) -> torch.Tensor:
        """
        Output:
            [P] float64
        """
        if self.seen != len(self.merger.track):
            raise ValueError(f"{self.seen} validation segments seen, {len(self.merger.track)} expected")
        preds, labels = self.transform(self.sums / self.merger.counts[None, :, None]), self.merger.labels
        if self.batch_size is None: #per-song validation
            return self.scorer(preds, labels)
        #per-segment validation
        # 1. Cut the validation segments, in dataset order, into MARBLE's batches. 
        # 2. Score each batch on its own. scorer returns [P], one value per probe.
        # 3. Multiply each batch's score by its size, add them up, and divide by the number of segments.
        return sum(self.scorer(preds[:, start:start + self.batch_size], labels[start:start + self.batch_size])
                   * len(labels[start:start + self.batch_size])
                   for start in range(0, len(labels), self.batch_size)) / len(labels)


class ChordAccuracyMonitor:
    """
    MARBLE's validation chord accuracy for every probe of a stack. MARBLE logs ChordAccuracy's value on each
    validation batch (correct frames / frames whose label is not -1; 0 without such frames) and Lightning averages
    these values over the batches, weighted by batch size.
    """

    def __init__(self, metric, name: str, batch_size: int):
        """
        Input:
            metric: the config's ChordAccuracy (its ignore_index)
            name: the monitored metric's name (unused)
            batch_size: MARBLE's validation batch size (the config's data batch_size)
        """
        self.ignore_index, self.batch_size, self.weighted_sum, self.segments = metric.ignore_index, batch_size, 0, 0

    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        """
        Input:
            logits: [P, B * T, C] of the next B segments, in split order; B a multiple of batch_size (but at the end)
            labels: [B, T] chord classes, ignore_index (-1) = ignored
        """
        correct = logits.argmax(dim=-1).view(len(logits), *labels.shape) == labels         # [P, B, T]
        valid = labels != self.ignore_index
        for start in range(0, len(labels), self.batch_size):                               # MARBLE's batches
            c, v = correct[:, start:start + self.batch_size], valid[start:start + self.batch_size]
            accuracy = (c & v).sum(dim=(1, 2)).double() / v.sum().clamp(min=1)              # 0 without valid frames
            self.weighted_sum = self.weighted_sum + accuracy * len(v)
            self.segments += len(v)

    def compute(self) -> torch.Tensor:
        """
        Output:
            [P] float64
        """
        return self.weighted_sum / self.segments


BEAT_HEADS = {"beat_f1": 0, "downbeat_f1": 1}   # beat-tracking test metric -> output head; tempo metrics are not
                                               # computed: the tempo loss weight is 0 in every MARBLE config


def decode_beats(name: str, logits: torch.Tensor, labels: torch.Tensor, task_args: dict) -> tuple:
    """
    MARBLE's beat-tracking test step (GTZANBeatTracking ProbeAudioTask.test_step) for one metric: the head's
    sigmoid activations are decoded into beat times by madmom's DBN, segment by segment, and turned into a beat mask.
    Input:
        name: test metric name in BEAT_HEADS, e.g. "beat_f1"
        logits: [B, T, 3] (beat, downbeat, tempo); labels: [B, T, 2] (beat, downbeat masks)
        task_args: the probe config's model init_args (its fps)
    Output:
        (estimated masks [B, T], reference masks [B, T]), the metric's update arguments
    """
    head, fps = BEAT_HEADS[name], task_args["fps"]
    dbn = DBNBeatTrackingProcessor(fps=fps)
    act = torch.sigmoid(logits[..., head]).cpu().numpy()
    est = torch.stack([torch.from_numpy(times_to_mask(dbn(a), len(a), fps)) for a in act])
    return est, labels[..., head].cpu()


class BeatF1Monitor:
    """
    MARBLE's validation beat (or downbeat) F-measure for every probe of a stack, as GTZANBeatTracking's
    validation_step computes it: the head's sigmoid activations of each segment are decoded by madmom's DBN (batched
    on the GPU, dbn.py) and TimeEventFMeasure matches the beats to the reference beats within its tolerance; the
    matched, estimated and reference counts are summed over the split, and the F-measure is computed once.
    """

    def __init__(self, metric, name: str, batch_size: int):
        """
        Input:
            metric: the config's TimeEventFMeasure (label_freq: the DBN's fps; tol; threshold)
            name: the monitored metric's name, "beat_f1" or "downbeat_f1" (BEAT_HEADS)
            batch_size: unused (the F-measure is computed over the whole split)
        """
        self.head, self.threshold, self.dbn = BEAT_HEADS[name], metric.threshold, batched_dbn(metric.label_freq)
        fps, self.window = metric.label_freq, math.floor(metric.tol * metric.label_freq)
        if min(abs(k / fps - metric.tol) for k in (self.window, self.window + 1)) < 1e-4:
            raise ValueError(f"tol {metric.tol} s is too close to a whole number of frames at {fps} fps")
        # DBN beats are more than two windows apart, so no reference beat is within reach of two of them: the maximum
        # matching mir_eval finds is then the number of beats with a reference beat within the window
        if self.dbn.min_beat_gap <= 2 * self.window:
            raise ValueError(f"DBN beats can be {self.dbn.min_beat_gap} frames apart, the window is {self.window}")
        self.counts = 0                                                  # [3, P]: matched, estimated, reference beats

    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        """
        Input:
            logits: [P, B * T, 3] of the next B segments (beat, downbeat, tempo)
            labels: [B, T, 2] beat and downbeat masks
        """
        probes, (segments, frames) = len(logits), labels.shape[:2]
        act = torch.sigmoid(logits[..., self.head]).reshape(probes * segments, frames)
        est = self.dbn.beats(act).view(probes, segments, frames) & (1.0 > self.threshold)   # mask: 1 at each beat
        ref = labels[..., self.head] > self.threshold                                       # [B, T]
        near_ref = F.max_pool1d(ref[:, None].float(), 2 * self.window + 1, 1, self.window)[:, 0] > 0
        self.counts = self.counts + torch.stack([(est & near_ref).sum(dim=(1, 2)), est.sum(dim=(1, 2)),
                                                 ref.sum().expand(probes)])

    def compute(self) -> torch.Tensor:
        """
        Output:
            [P] float64, TimeEventFMeasure's value (float32, as MARBLE logs it): 1 without estimated and reference
            beats, 0 without either or without matches, else mir_eval's F-measure
        """
        matched, estimated, reference = self.counts.double()
        precision, recall = matched / estimated, matched / reference
        f1 = 2.0 * precision * recall / (precision + recall)
        f1 = torch.where((estimated == 0) | (reference == 0) | (matched == 0), 0.0, f1)
        return torch.where((estimated == 0) & (reference == 0), 1.0, f1).float().double()


# Loss class_path -> how the targets are passed to it (class indices, or floats like the logits) and the
# transform MARBLE's probe applies to (track-merged) logits before its metrics. MARBLE's own frame-level losses are
# computed as the torch loss they wrap (`as`; extract.py crops frames to equal length, their time_dim_mismatch_tol);
# `ignore` is a target value that does not count. A loss not listed raises KeyError.
LOSSES = {
    "torch.nn.CrossEntropyLoss":  {"float_targets": False, "transform": identity},        # GS, GTZAN: class index
    "torch.nn.BCEWithLogitsLoss": {"float_targets": True,  "transform": torch.sigmoid},   # MTT, MTG: multi-hot tags
    "torch.nn.MSELoss":           {"float_targets": True,  "transform": identity},        # EMO: regression targets
    "marble.tasks.Chords1217.probe.ChordCrossEntropyLoss": {                             # chords: class per frame
        "float_targets": False, "transform": identity, "ignore": -1,
        "as": {"class_path": "torch.nn.CrossEntropyLoss", "init_args": {"ignore_index": -1}}},
    "marble.tasks.GTZANBeatTracking.probe.CustomBCEWithLogitsLoss": {                    # beat, downbeat masks
        "float_targets": True, "transform": torch.sigmoid, "as": {"class_path": "torch.nn.BCEWithLogitsLoss"}},
}

# Frame-level probe class whose test step decodes the logits before its metrics -> the decoding, and the test metrics
# it computes; the metrics accumulate over the split (on_test_epoch_end). Other frame-level tasks log each test
# batch's metric values (BaseTask), averaged over batches weighted by batch size.
FRAME_TEST_DECODING = {"marble.tasks.GTZANBeatTracking.probe.ProbeAudioTask": (decode_beats, BEAT_HEADS)}

# Monitored metric class_path -> how every probe is scored at once. Clip-level tasks: a `scorer` of all segment or
# song predictions, and the init_args MARBLE's configs give the metric; a config may set only these (to these
# values) and ANY_VALUE_ARGS, and settings it leaves out take the metric's defaults, which the scorer computes.
# Frame-level tasks: a `monitor` class that accumulates batch by batch, built from the config's own metric object,
# whose settings it follows. Each entry is tested against its metric class in tests/test_grid_search.py. A metric
# not listed raises KeyError.
MONITOR_METRICS = {
    "torchmetrics.Accuracy":                  {"scorer": accuracy,     "init_args": {"task": "multiclass"}},
    "marble.tasks.GS.probe.KeyWeightedScore": {"scorer": gs_key_score, "init_args": {}},
    "torchmetrics.AUROC":                     {"scorer": macro_auroc,
                                               "init_args": {"task": "multilabel", "average": "macro"}},
    "torchmetrics.R2Score":                   {"scorer": uniform_r2,   "init_args": {"multioutput": "uniform_average"}},
    "marble.tasks.Chords1217.probe.ChordAccuracy":               {"monitor": ChordAccuracyMonitor},
    "marble.tasks.GTZANBeatTracking.metrics.TimeEventFMeasure": {"monitor": BeatF1Monitor},
}
ANY_VALUE_ARGS = ("num_classes", "num_labels")           # the number of classes or tags: any value


def monitor_factory(name: str, metric_cfg: dict, transform: callable, merger: TrackMerger,
                    batch_size: int | None) -> callable:
    """
    What makes a fresh monitor of the monitored validation metric, which scores every probe of a stack at once as
    the config's own metric class would. A config setting what a clip-level scorer does not compute is refused.
    Input:
        name: the monitored metric's name in the config, e.g. "auroc", "beat_f1"
        metric_cfg: {"class_path", "init_args"} of the monitored metric
        transform: the loss's transform (LOSSES)
        merger: TrackMerger of the validation split (used by clip-level tasks)
        batch_size: MARBLE's validation batch size; None for clip-level tasks validated per song
    Output:
        function () -> monitor with update(logits [P, R, C], labels of the batch's segments) and compute() -> [P]
    """
    # e.g. MTT's val/auroc: metric = "torchmetrics.AUROC",
    #                       args = {"task": "multilabel", "num_labels": 50, "average": "macro"}
    metric, args = metric_cfg["class_path"], metric_cfg.get("init_args", {})
    entry = MONITOR_METRICS[metric]                                       # KeyError for an unsupported metric
    if "monitor" in entry:                                                # frame-level: follows the metric object
        return partial(entry["monitor"], instantiate_from_config(metric_cfg), name, batch_size)
    unsupported = {k: v for k, v in args.items()
                   if k not in ANY_VALUE_ARGS and (k, v) not in entry["init_args"].items()}
    if unsupported:
        raise ValueError(f"the {metric} scorer computes {entry['init_args']}; the config also sets {unsupported}")
    return partial(SegmentMonitor, entry["scorer"], transform, merger, batch_size)
