"""
Cache time-averaged encoder features for a MARBLE clip-level probe task, so a grid of probes can be
trained without running the encoder again.

Reads an existing probe config, builds its datamodule and encoder exactly as MARBLE's probe does, runs
each split through the frozen encoder once (bf16 autocast, as the configs' `precision: bf16`), averages
every layer over time, and writes:
    <out>/{train,val,test}.pt  {"feats": [N, L, H] float32, "labels": [N, ...], "keys": N track keys}
    <out>/meta.json            config, encoder, clip and track counts, MARBLE commit, timing

Averaging over time before choosing or mixing layers is exact for MARBLE's clip-level probes: layer
selection, the learned layer weighted sum and TimeAvgPool are all linear, so their order does not matter.

Usage (from the MARBLE root):
    python -m marble.grid_search.extract -c configs/probe.MERT-v1-95M.GS.yaml --out <cache_root>/GS/MERT-v1-95M
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from marble.core.utils import instantiate_from_config

SPLITS = ("train", "val", "test")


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


@torch.inference_mode()
def extract_split(encoder: torch.nn.Module, dataset, batch_size: int, num_workers: int) -> dict:
    """
    Run one split through the encoder and average every layer over time.
    Input:
        encoder: MARBLE encoder on the GPU, returning a tuple of L tensors [B, T, H] (or one tensor)
        dataset: MARBLE dataset whose items are (audio, label, key); key groups clips into tracks
        batch_size, num_workers: DataLoader settings
    Output:
        {"feats": [N, L, H] float32, "labels": [N, ...], "keys": list of N track keys}, on the CPU,
        in dataset order
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    feats, labels, keys = [], [], []
    for x, y, key in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = encoder(x.cuda(non_blocking=True))
        hidden = getattr(hidden, "hidden_states", hidden)           # HF outputs (MERT), as BaseEmbTransform does
        if isinstance(hidden, torch.Tensor):
            hidden = (hidden,)
        feats.append(torch.stack([h.float().mean(dim=1) for h in hidden], dim=1).cpu())   # [B, L, H]
        labels.append(y)
        keys.extend(key)
    return {"feats": torch.cat(feats), "labels": torch.cat(labels), "keys": keys}


def git_state() -> dict:
    """
    Record which MARBLE code produced the cache.
    Output:
        {"commit": short hash, "uncommitted": `git status --porcelain` lines}
    """
    run = lambda *cmd: subprocess.run(["git", *cmd], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "--short", "HEAD"), "uncommitted": run("status", "--porcelain").splitlines()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache time-averaged encoder features for a MARBLE probe task.")
    parser.add_argument("-c", "--config", required=True, help="MARBLE probe config, e.g. configs/probe.MERT-v1-95M.GS.yaml")
    parser.add_argument("--out", required=True, help="output folder; must not exist yet")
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
        "precision": "bf16 autocast; time average in float32",
        "marble": git_state(),
        "gpu": torch.cuda.get_device_name(),
        "splits": {},
    }
    for split in SPLITS:
        start = time.time()
        data = extract_split(encoder, getattr(datamodule, f"{split}_dataset"), datamodule.batch_size, datamodule.num_workers)
        torch.save(data, partial / f"{split}.pt")
        meta["splits"][split] = {
            "clips": len(data["keys"]),
            "tracks": len(set(data["keys"])),
            "feats_shape": list(data["feats"].shape),
            "seconds": round(time.time() - start, 1),
        }
        print(split, meta["splits"][split], flush=True)
    (partial / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    partial.rename(out)


if __name__ == "__main__":
    main()
