"""
Cache encoder features for a MARBLE probe task, so a grid of probes can be trained without running the encoder
again.

Reads an existing probe config, builds its datamodule and encoder exactly as MARBLE's probe does, runs each split
through the frozen encoder once (bf16 autocast, as the configs' `precision: bf16`) and writes, per split:
    clip-level tasks (default): every layer averaged over time
        <out>/{split}.pt   {"feats": [N, L, H] float32, "labels": [N, ...], "keys": N track keys}
    frame-level tasks (--per_frame: chords, beats): every frame kept
        <out>/{split}.npy  [N, L, T, H] bf16 features, kept on disk (stored as int16 bits; read with load_split)
        <out>/{split}.pt   {"labels": [N, T, ...], "keys": N track keys, "frame_sum", "frame_sq_sum": [L, H] float64
                            sums over the split's frames, for z-scoring}
    <out>/meta.json        config, encoder, clip and track counts, MARBLE commit, timing

Averaging over time before choosing or mixing layers is exact for MARBLE's clip-level probes: layer selection,
the learned layer weighted sum and TimeAvgPool are all linear, so their order does not matter.

Usage (from the MARBLE root):
    python -m marble.grid_search.extract -c configs/probe.MERT-v1-95M.GS.yaml --out <cache_root>/GS/MERT-v1-95M
    python -m marble.grid_search.extract -c configs/probe.MERT-v1-95M.Chords1217.yaml --per_frame \
        --out <cache_root>/Chords1217/MERT-v1-95M
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from marble.core.utils import instantiate_from_config

SPLITS = ("train", "val", "test")
MAX_FRAME_MISMATCH = 5          # Following MARBLE, the largest difference, in frames, allowed between the encoder's frame count for a clip and the label's frame count.


def check_deterministic(data_cfg: dict) -> None:
    """
    Refuse configs whose training clips change between epochs: a cache would keep only one draw.
    Input:
        data_cfg: the config's `data` section
    Output:
        None; raises ValueError on channel_mode `random` or train-only audio transforms (augmentation)
    """
    args = data_cfg["init_args"]
    for split in SPLITS:
        if args[split].get("init_args", {}).get("channel_mode") == "random":
            raise ValueError(f"{split} uses channel_mode: random; a cache would keep one random draw")
    transforms = args.get("audio_transforms") or {}
    if transforms.get("train", []) != transforms.get("test", []):
        raise ValueError("train audio_transforms differ from test (augmentation?); a cache would freeze it")


def label_tensor(y) -> torch.Tensor:
    """
    Labels of a batch as one tensor. MARBLE's beat-tracking dataset gives a dict of frame sequences and a per-clip
    tempo; the sequences are stacked in dict order and the tempo is dropped (its loss weight is 0 in every MARBLE
    beat-tracking config).
    Input:
        y: [B, ...] tensor, or dict of tensors
    Output:
        [B, ...] tensor, e.g. {"beat": [B, T], "downbeat": [B, T], "tempo": [B]} -> [B, T, 2]
    """
    if isinstance(y, dict):
        return torch.stack([v for v in y.values() if v.dim() == 2], dim=-1)
    return y


@torch.inference_mode()
def extract_split(encoder: torch.nn.Module, dataset, batch_size: int, num_workers: int,
                  frames_path: Path | None = None, device: str = "cuda") -> dict:
    """
    Run one split through the encoder.
    Input:
        encoder: MARBLE encoder on `device`, returning a tuple of L tensors [B, T, H] (or one tensor)
        dataset: MARBLE dataset whose items are (audio, label, key); key groups clips into tracks
        batch_size, num_workers: DataLoader settings
        frames_path: None = average every layer over time; else write every frame to this .npy file
        device: "cuda" (bf16 autocast), or "cpu" for tests
    Output:
        a dict on the CPU, in dataset order (N clips, L layers, T frames, H hidden size)

        clip-level tasks (frames_path None): 
            "feats":  [N, L, H] float32, every layer averaged over time
            "labels": [N, ...] one per clip
            "keys":   N track keys

        frame-level tasks (frames_path given): 
            "labels": [N, T, ...] one per frame, cropped with the features to the shorter of the two
            "keys":   N track keys
            "frame_sum", "frame_sq_sum": [L, H] float64 sums of x and x^2 over the split's frames; the training
                      split's give the mean and std for z-scoring without reading the features again
            The features [N, L, T, H] are not in the dict: too large for memory, they are written batch by batch
            to frames_path (bf16) and read from disk as training needs them.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    feats, labels, keys = [], [], []
    frames, start = None, 0
    for x, y, key in loader:
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            hidden = encoder(x.to(device, non_blocking=True))
        hidden = getattr(hidden, "hidden_states", hidden)           # HF outputs (MERT), as BaseEmbTransform does
        if isinstance(hidden, torch.Tensor):
            hidden = (hidden,)
        h, y = torch.stack(hidden, dim=1), label_tensor(y)          # h: [B, L, T, H]
        keys.extend(key)
        if frames_path is None:                                     # clip-level: average every layer over time
            feats.append(h.float().mean(dim=2).cpu())               # [B, L, H]
        else:                                                       # per frame: crop to the labels, write to disk
            if abs(h.shape[2] - y.shape[1]) > MAX_FRAME_MISMATCH:
                raise ValueError(f"encoder frames {h.shape[2]} vs label frames {y.shape[1]}: check label_freq")
            #crop to the shorter of the two
            t = min(h.shape[2], y.shape[1])
            h, y = h[:, :, :t].bfloat16(), y[:, :t]
            if frames is None:                                      # [N, L, T, H], bf16 bits as int16
                frames = np.lib.format.open_memmap(frames_path, mode="w+", dtype=np.int16,
                                                   shape=(len(dataset), *h.shape[1:]))
                frame_sum = torch.zeros(h.shape[1], h.shape[3], dtype=torch.float64, device=h.device)
                frame_sq_sum = torch.zeros_like(frame_sum)
            frames[start:start + len(h)] = h.view(torch.int16).cpu().numpy()
            start += len(h)
            frame_sum += h.double().sum(dim=(0, 2))
            frame_sq_sum += h.double().square().sum(dim=(0, 2))
        labels.append(y)                                            # [B, ...] per clip, or [B, t, ...] per frame
    if frames_path is None:
        return {"feats": torch.cat(feats), "labels": torch.cat(labels), "keys": keys}
    frames.flush()
    return {"labels": torch.cat(labels), "keys": keys, "frame_sum": frame_sum.cpu(), "frame_sq_sum": frame_sq_sum.cpu()}


def load_split(cache_dir: str, split: str) -> dict:
    """
    Read one split of a cache written by this script.
    Input:
        cache_dir: the cache folder
        split: "train", "val" or "test"
    Output:
        the dict extract_split returned, on the CPU (N clips, L layers, T frames, H hidden size)
        clip-level cache ({split}.pt):
            "feats":  [N, L, H] float32, every layer averaged over time
            "labels": [N, ...] one per clip
            "keys":   N track keys; the clips of one song share a key
        frame-level cache ({split}.pt and {split}.npy):
            "feats":  [N, L, T, H] bf16, memory-mapped from {split}.npy: read from disk only where it is indexed
            "labels": [N, T, ...] one per frame
            "keys":   N track keys
            "frame_sum", "frame_sq_sum": [L, H] float64 sums of x and x^2 over the split's frames, for z-scoring
    Example:
        GiantSteps train, UMT encoder: "feats" [3687, 25, 384], "labels" [3687] key classes 0-23,
        "keys" 3687 song ids such as "0005061", 923 distinct
    """
    data = torch.load(Path(cache_dir) / f"{split}.pt")
    frames = Path(cache_dir) / f"{split}.npy"
    if frames.exists():
        data["feats"] = torch.from_numpy(np.load(frames, mmap_mode="c")).view(torch.bfloat16)
    return data


def git_state() -> dict:
    """
    Record which MARBLE code produced the cache.
    Output:
        {"commit": short hash, "uncommitted": `git status --porcelain` lines}
    """
    run = lambda *cmd: subprocess.run(["git", *cmd], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "--short", "HEAD"), "uncommitted": run("status", "--porcelain").splitlines()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache encoder features for a MARBLE probe task.")
    parser.add_argument("-c", "--config", required=True, help="MARBLE probe config, e.g. configs/probe.MERT-v1-95M.GS.yaml")
    parser.add_argument("--out", required=True, help="output folder; must not exist yet")
    parser.add_argument("--per_frame", action="store_true", help="keep every frame (frame-level tasks)")
    args = parser.parse_args()

    text = Path(args.config).read_text()
    cfg = yaml.safe_load(text)
    check_deterministic(cfg["data"])
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} exists; never overwrite a cache")
    partial = out.with_name(out.name + ".partial")              # renamed to `out` only when every split is done
    partial.mkdir(parents=True, exist_ok=True)

    datamodule = instantiate_from_config(cfg["data"])
    datamodule.setup("fit")                                     # builds train, val and test
    encoder = instantiate_from_config(cfg["model"]["init_args"]["encoder"]).cuda().eval()

    meta = {
        "config": args.config,
        "config_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "encoder": cfg["model"]["init_args"]["encoder"],
        "per_frame": args.per_frame,
        "precision": "bf16 autocast; " + ("frames stored in bf16" if args.per_frame else "time average in float32"),
        "marble": git_state(),
        "gpu": torch.cuda.get_device_name(),
        "splits": {},
    }
    for split in SPLITS:
        start = time.time()
        data = extract_split(encoder, getattr(datamodule, f"{split}_dataset"), datamodule.batch_size,
                             datamodule.num_workers, partial / f"{split}.npy" if args.per_frame else None)
        torch.save(data, partial / f"{split}.pt")
        meta["splits"][split] = {
            "clips": len(data["keys"]),
            "tracks": len(set(data["keys"])),
            "labels_shape": list(data["labels"].shape),
            "seconds": round(time.time() - start, 1),
        }
        print(split, meta["splits"][split], flush=True)
    (partial / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    partial.rename(out)


if __name__ == "__main__":
    main()
