"""
Scoring for grid search, kept identical to MARBLE's probe tasks: clip logits are averaged per track (as in
MARBLE's on_test_epoch_end), and scores come from the config's own metric classes.
"""
import numpy as np
import torch

from marble.core.utils import instantiate_from_config


class TrackMerger:
    """Average clip logits per track (MARBLE's track-level test aggregation)."""

    def __init__(self, keys: list, labels: torch.Tensor):
        """
        Input:
            keys: N track keys, one per clip (the dataset's `ori_uid` or path)
            labels: [N] clip labels; every clip of a track must have the same label
        """
        _, track = np.unique(np.asarray(keys), return_inverse=True)
        self.track = torch.as_tensor(track, dtype=torch.long)                # [N] track of each clip
        self.counts = torch.bincount(self.track)                             # [T] clips per track
        self.labels = torch.zeros(len(self.counts), dtype=labels.dtype).index_copy_(0, self.track, labels)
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


def metric_score(metric_cfg: dict, logits: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Score predictions with a fresh instance of a config metric, as MARBLE's probe does.
    Input:
        metric_cfg: {"class_path", "init_args"} of one metric
        logits: [n, C]; labels: [n]
    Output:
        the metric's value
    """
    metric = instantiate_from_config(metric_cfg)
    metric.update(logits.cpu(), labels.cpu())
    return float(metric.compute())


def score_table(metric_cfg: dict, num_classes: int, check_items: int = 2000) -> torch.Tensor:
    """
    Per-item score of every (reference, estimate) class pair, from the config's own metric class, so thousands
    of probes can be scored with one lookup. Valid only for metrics that average a per-item score (accuracy,
    MIREX key score); this is checked against the metric itself on random predictions.
    Input:
        metric_cfg: {"class_path", "init_args"} of one metric
        num_classes: C
        check_items: random items for the check
    Output:
        [C, C] float64, rows = reference class, columns = estimated class
    """
    eye = torch.eye(num_classes)
    table = torch.tensor([[metric_score(metric_cfg, eye[est:est + 1], torch.tensor([ref]))
                           for est in range(num_classes)] for ref in range(num_classes)], dtype=torch.float64)
    gen = torch.Generator().manual_seed(0)
    labels = torch.randint(num_classes, (check_items,), generator=gen)
    logits = torch.randn(check_items, num_classes, generator=gen)
    expected = metric_score(metric_cfg, logits, labels)
    if not np.isclose(table_score(table, logits.argmax(-1)[None], labels).item(), expected, atol=1e-6):
        raise ValueError(f"{metric_cfg['class_path']} is not a mean of per-item scores; the lookup table is invalid")
    return table


def table_score(table: torch.Tensor, preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    Input:
        table: [C, C] from score_table
        preds: [P, n] predicted classes of P probes; labels: [n] reference classes
    Output:
        [P] float64 mean per-item score of each probe
    """
    return table.to(preds.device)[labels[None, :], preds].mean(dim=1)
