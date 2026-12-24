"""
Write a MARBLE probe config that trains the probe a grid search selected, so MARBLE alone can reproduce it.

Starts from the config the features were extracted with (encoder and data as cached; the grid search read its task
settings from the same file) and applies the winner of MARBLE's protocol (each probe tested at its last epoch, as
MARBLE's LoadLatestCheckpointCallback does) with the grid's training settings:
    layer k        -> LayerSelector [k]; weighted_sum -> LayerWeightedSum over every layer (TimeAvgPool kept)
    hidden_layers, dropout, activation -> the config's MLP decoder
    batch_size B   -> MARBLE's batch size b with accumulate_grad_batches B / b on one GPU, so validation batches
                      stay MARBLE's
    lr, weight_decay, betas, eps -> torch.optim.Adam; lr_plateau -> ReduceLROnPlateau;
    early_stopping -> EarlyStopping; max_epochs, precision, seed
With several results files (layer shards of one grid), the winner is the one with the best validation score.

Usage (from the MARBLE root):
    python -m marble.grid_search.export_config --name UMT-bestrq0.2 --out configs/probe.UMT-bestrq0.2.GS.yaml \
        --results <grid_root>/GS/<encoder>/jukemir_<commit>/results.json
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import yaml

PROTOCOL = "last_epoch"


def select_winner(results_paths: list[str]) -> tuple[dict, dict]:
    """
    Input:
        results_paths: results.json files of one grid search (one, or one per layer shard)
    Output:
        (results, winner): the file holding the best MARBLE-protocol validation score, and its winner
            ({"setting", "val", "test", "describe", ...})
    """
    runs = [json.loads(Path(p).read_text()) for p in results_paths]
    if len({(r["cache_dir"], json.dumps(r["train_cfg"], sort_keys=True)) for r in runs}) != 1:
        raise ValueError("results files come from different caches or training settings")
    results = max(runs, key=lambda r: r["winners"][PROTOCOL]["all"]["val"][PROTOCOL])
    return results, results["winners"][PROTOCOL]["all"]


def find_mlps(node: dict) -> list[dict]:
    """
    Input:
        node: a decoder entry {"class_path", "init_args"}, possibly holding other decoders (the beat-tracking
            decoder holds its MLP as joint_decoder)
    Output:
        the init_args of every decoder with hidden_layers in it (MLPDecoder, MLPDecoderKeepTime), to change in place
    """
    args = node.get("init_args", {})
    if "hidden_layers" in args:
        return [args]
    return [mlp for v in args.values() if isinstance(v, dict) and "class_path" in v for mlp in find_mlps(v)]


def export(cfg: dict, setting: dict, train_cfg: dict, name: str, task: str) -> dict:
    """
    Input:
        cfg: the extraction config (MARBLE probe config)
        setting: the winner's grid setting {"layer", "standardize", "hidden_layers", "dropout", "batch_size", "lr",
            "weight_decay"}
        train_cfg: the grid's training settings (results.json "train_cfg")
        name: encoder name for output folders and the logger, e.g. "UMT-bestrq0.2"
        task: task name, e.g. "GS"
    Output:
        the new config; cfg is not changed
    """
    if setting["standardize"]:
        raise ValueError("MARBLE has no z-scoring of features; the winner must use raw features")
    cfg = copy.deepcopy(cfg)
    run = f"probe.{task}.{name}"
    cfg["seed_everything"] = train_cfg["seed"]

    trainer = cfg["trainer"]
    batch = cfg["data"]["init_args"]["batch_size"]
    if setting["batch_size"] % batch:
        raise ValueError(f"grid batch size {setting['batch_size']} is not a multiple of MARBLE's {batch}")
    trainer.pop("strategy", None)                                   # one GPU: the grid's batch is per step
    trainer.update(devices=[0], accumulate_grad_batches=setting["batch_size"] // batch,
                   precision=train_cfg["precision"], max_epochs=train_cfg["max_epochs"])
    for callback in trainer["callbacks"]:
        kind, args = callback["class_path"].split(".")[-1], callback.setdefault("init_args", {})
        if kind == "ModelCheckpoint":
            args["dirpath"] = f"./output/{run}/checkpoints/"
        elif kind == "EarlyStopping":
            args.update(train_cfg["early_stopping"])
    trainer["logger"]["init_args"].update(name=run, save_dir=f"./output/{run}/")

    model = cfg["model"]["init_args"]
    layers = model["emb_transforms"][0]
    if setting["layer"] == "weighted_sum":
        num_layers = layers.get("init_args", {}).get("num_layers")
        if num_layers is None:
            raise ValueError(f"{layers['class_path']} does not give the number of layers for LayerWeightedSum")
        layers = {"class_path": "marble.modules.transforms.LayerWeightedSum", "init_args": {"num_layers": num_layers}}
    else:
        layers = {"class_path": "marble.modules.transforms.LayerSelector", "init_args": {"layers": [setting["layer"]]}}
    model["emb_transforms"][0] = layers
    mlps = [mlp for decoder in model["decoders"] for mlp in find_mlps(decoder)]
    if len(mlps) != 1:
        raise ValueError(f"expected one MLP decoder, found {len(mlps)}")
    mlps[0].update(hidden_layers=list(setting["hidden_layers"]), dropout=setting["dropout"],
                   activation_fn={"class_path": train_cfg["activation"]})

    if cfg["optimizer"]["class_path"] != "torch.optim.Adam":
        raise ValueError(f"the grid trains with torch.optim.Adam, not {cfg['optimizer']['class_path']}")
    cfg["optimizer"]["init_args"] = {"lr": setting["lr"], "betas": list(train_cfg["optimizer"]["betas"]),
                                     "eps": train_cfg["optimizer"]["eps"], "weight_decay": setting["weight_decay"]}
    cfg["lr_scheduler"] = {"class_path": "lightning.pytorch.cli.ReduceLROnPlateau",
                           "init_args": {"monitor": train_cfg["monitor"], "mode": "max", **train_cfg["lr_plateau"]}}
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a MARBLE config for a grid search's selected probe.")
    parser.add_argument("--results", nargs="+", required=True, help="results.json of the grid (one per layer shard)")
    parser.add_argument("--name", required=True, help="encoder name for output folders, e.g. UMT-bestrq0.2")
    parser.add_argument("--out", required=True, help="config to write, e.g. configs/probe.UMT-bestrq0.2.GS.yaml")
    args = parser.parse_args()

    results, winner = select_winner(args.results)
    meta = results["cache_meta"]
    text = Path(meta["config"]).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != meta["config_sha256"]:
        raise ValueError(f"{meta['config']} changed since the features were extracted")
    task = Path(results["cache_dir"]).parent.name
    cfg = export(yaml.safe_load(text), winner["setting"], results["train_cfg"], args.name, task)
    header = [f"# {task}: the probe selected by grid search ({PROTOCOL} protocol), for MARBLE to train and test.",
              f"# Encoder features: {results['cache_dir']}",
              *[f"# Grid results: {p}" for p in args.results],
              f"# Winner: {winner['describe']}",
              f"# Grid scores: val {winner['val'][PROTOCOL]:.4f}, test "
              + ", ".join(f"{k} {v:.4f}" for k, v in winner["test"].items())]
    Path(args.out).write_text("\n".join(header) + "\n" + yaml.safe_dump(cfg, sort_keys=False))
    print(f"{args.out}: {winner['describe']}")


if __name__ == "__main__":
    main()
