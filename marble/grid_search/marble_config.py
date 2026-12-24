"""
The MARBLE probe config that trains the probe a grid search selected, so MARBLE alone can reproduce it (run.py writes
it as <out>/marble_config.yaml).

Starts from the config the features were extracted with (<cached_feature_dir>/config.yaml: encoder and data as
cached; the grid search read its task settings from the same file) and applies the selected probe with the grid's
training settings:
    layer k        -> LayerSelector [k]; weighted_sum -> LayerWeightedSum over every layer (TimeAvgPool kept)
    hidden_layers, dropout, activation -> the config's MLP decoder
    batch_size B   -> MARBLE's batch size b with accumulate_grad_batches B / b on one GPU, so validation batches
                      stay MARBLE's
    lr, weight_decay, betas, eps -> torch.optim.Adam; lr_plateau -> ReduceLROnPlateau;
    early_stopping -> EarlyStopping; max_epochs, precision, seed
"""
import copy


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


def build_marble_config(cfg: dict, setting: dict, train_cfg: dict, num_layers: int, name: str, task: str) -> dict:
    """
    Input:
        cfg: the extraction config (<cached_feature_dir>/config.yaml)
        setting: the selected probe's grid setting {"layer", "hidden_layers", "dropout", "batch_size", "lr",
            "weight_decay"}
        train_cfg: the grid's training settings (utils.merge_cfg)
        num_layers: L of the cached features, the layers LayerWeightedSum sums over
        name: encoder name for MARBLE's output folders and logger, e.g. the feature folder's name
        task: task name, e.g. "GS"
    Output:
        the new config; cfg is not changed
    Example:
        GS, layer 19, MLP[512], batch 64, lr 1e-4, dropout 0.5, wd 1e-4 -> LayerSelector [19], MLPDecoder
        hidden_layers [512] dropout 0.5, Adam lr 1e-4 weight_decay 1e-4, batch_size 16 x accumulate_grad_batches 4
    """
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
    if setting["layer"] == "weighted_sum":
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
