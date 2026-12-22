"""
Read a grid file and a MARBLE probe config into concrete probe settings.

A setting is a dict with the keys
    layer (int, or "weighted_sum"), standardize (bool), hidden_layers (tuple), dropout (float),
    batch_size (int), lr (float), weight_decay (float).
"""
import itertools

import yaml

# The keys of the grid file's `grid` section, which are also the keys of every setting.
KEYS = {"layer", "standardize", "hidden_layers", "batch_size", "lr", "dropout", "weight_decay"}


def typecast(setting: dict) -> dict:
    """
    Give a setting fixed types (hidden_layers a tuple, so settings can be compared and grouped).
    Input:
        setting: dict with the 7 setting keys
    Output:
        new dict with the same keys
    """
    return {
        "layer": setting["layer"] if setting["layer"] == "weighted_sum" else int(setting["layer"]),
        "standardize": bool(setting["standardize"]),
        "hidden_layers": tuple(int(h) for h in setting["hidden_layers"]),
        "dropout": float(setting["dropout"]),
        "batch_size": int(setting["batch_size"]),
        "lr": float(setting["lr"]),
        "weight_decay": float(setting["weight_decay"]),
    }


def get_all_probe_settings(grid: dict, num_layers: int) -> list[dict]:
    """
    Every combination of the grid's values, with layer `each` expanded to every encoder layer, and settings
    that train identically (dropout on a linear probe) kept once.
    Input:
        grid: {grid key: list of values}, all keys of KEYS present
        num_layers: L, layers in the cached features
    Output:
        list of settings, in grid order
    Example:
        layer [each, weighted_sum] with L = 25 and the JukeMIR grid -> 26 x 144 = 3744 settings
    """
    if set(grid) != KEYS:
        raise ValueError(f"grid keys must be exactly {sorted(KEYS)}; got {sorted(grid)}")
    settings, seen = [], set()
    for values in itertools.product(*grid.values()):
        raw = dict(zip(grid, values))
        layers = range(num_layers) if raw["layer"] == "each" else [raw["layer"]]
        for layer in layers:
            s = typecast({**raw, "layer": layer})
            if not s["hidden_layers"]:
                s["dropout"] = 0.0          # MLPDecoder drops out only after hidden layers: no effect on linear probes
            key = tuple(s.items())
            if key not in seen:
                seen.add(key)
                settings.append(s)
    return settings


TRAINING_KEYS = {
    "seed": None, "precision": None, "max_epochs": None, "activation": None,
    "frame_probes_per_stack": None, "frame_micro_batch_size": None,
    "optimizer": {"betas", "eps"},
    "early_stopping": {"patience", "min_delta"},
    "lr_plateau": {"factor", "patience", "threshold", "threshold_mode", "cooldown", "min_lr", "eps"},
}


def merge_cfg(grid_search_cfg: dict, task_cfg: dict) -> dict:
    """
    Merge common grid search configs and task-specific configs.
    Input:
        grid_search_cfg: grid file; its `training` section has exactly the keys of TRAINING_KEYS
        task_cfg: MARBLE probe config
    Output:
        {"seed", "precision", "max_epochs", "activation", "frame_probes_per_stack", "frame_micro_batch_size",
         "optimizer": {betas, eps}, "early_stopping": {patience, min_delta},
         "lr_plateau": {factor, patience, threshold, threshold_mode, cooldown, min_lr, eps},
         "out_dim": number of outputs, e.g. 24 classes; with several losses (beat tracking) one output per loss,
         "monitor": e.g. "val/weighted_score", "monitor_metric": e.g. "weighted_score"}
    """
    training = grid_search_cfg["training"]
    if set(training) != set(TRAINING_KEYS):
        raise ValueError(f"training keys {sorted(training)} != {sorted(TRAINING_KEYS)}")
    for key, sub in TRAINING_KEYS.items():
        if sub is not None and set(training[key]) != sub:
            raise ValueError(f"training.{key} keys {sorted(training[key])} != {sorted(sub)}")
    callbacks = task_cfg["trainer"].get("callbacks", [])
    stops = [c.get("init_args", {}) for c in callbacks if c["class_path"].endswith("EarlyStopping")]
    if len(stops) != 1 or stops[0].get("mode", "min") != "max":
        raise ValueError("expected one EarlyStopping callback with mode: max, to name the monitored metric")
    monitor = stops[0]["monitor"]
    split, monitor_metric = monitor.split("/")
    if split != "val":
        raise ValueError(f"monitor {monitor} is not a validation metric")
    stop, plateau = training["early_stopping"], training["lr_plateau"]
    model = task_cfg["model"]["init_args"]
    return {
        "seed": int(training["seed"]),
        "precision": str(training["precision"]),
        "max_epochs": int(training["max_epochs"]),
        "activation": training["activation"],
        "frame_probes_per_stack": int(training["frame_probes_per_stack"]),
        "frame_micro_batch_size": int(training["frame_micro_batch_size"]),
        "optimizer": {"betas": tuple(float(b) for b in training["optimizer"]["betas"]),
                      "eps": float(training["optimizer"]["eps"])},
        "early_stopping": {"patience": int(stop["patience"]), "min_delta": float(stop["min_delta"])},
        "lr_plateau": {"factor": float(plateau["factor"]), "patience": int(plateau["patience"]),
                       "threshold": float(plateau["threshold"]), "threshold_mode": plateau["threshold_mode"],
                       "cooldown": int(plateau["cooldown"]), "min_lr": float(plateau["min_lr"]),
                       "eps": float(plateau["eps"])},
        "out_dim": len(model["losses"]) if len(model["losses"]) > 1 else int(model["decoders"][0]["init_args"]["out_dim"]),
        "monitor": monitor,
        "monitor_metric": monitor_metric,
    }


def load_yaml(path: str) -> dict:
    """
    Input:
        path: YAML file
    Output:
        its contents
    """
    with open(path) as f:
        return yaml.safe_load(f)


def group_batchable_settings(settings: list[dict], probes_per_stack: int | None = None) -> list[list[int]]:
    """
    Group the settings whose probes can be trained together as one batch of probes: each training step runs one
    forward and one backward pass for all of them, with batched matrix multiplies (torch.bmm) over the probes.
    That needs the same parameter shapes and the same batches per epoch, i.e. the same hidden layers and the
    same batch size. Everything else may differ within a group, as a per-probe index or number: layer (which
    slice of the features), standardize (raw or z-scored copy), dropout rate, learning rate and weight decay.
    Groups larger than probes_per_stack are split, to bound GPU memory (frame-level tasks).
    Input:
        settings: list of settings
        probes_per_stack: largest group, None = no limit
    Output:
        list of groups, each a list of setting indices
    Example:
        JukeMIR grid, 25 layers: 4 groups (linear / MLP[512] x batch 64 / 256) of 468 or 1404 settings
    """
    groups = {}
    for i, s in enumerate(settings):
        groups.setdefault((s["hidden_layers"], s["batch_size"]), []).append(i)
    size = probes_per_stack or len(settings)
    return [idx[start:start + size] for idx in groups.values() for start in range(0, len(idx), size)]


def describe(setting: dict) -> str:
    """
    Input:
        setting
    Output:
        one-line description, e.g. "layer 8, raw, MLP(512), batch 64, lr 1e-03, dropout 0.2, wd 0"
    """
    head = f"MLP{list(setting['hidden_layers'])}" if setting["hidden_layers"] else "linear"
    layer = setting["layer"] if setting["layer"] == "weighted_sum" else f"layer {setting['layer']}"
    wd = "0" if setting["weight_decay"] == 0 else f"{setting['weight_decay']:.0e}"
    return (f"{layer}, {'z-scored' if setting['standardize'] else 'raw'}, {head}, batch {setting['batch_size']}, "
            f"lr {setting['lr']:.0e}, dropout {setting['dropout']:g}, wd {wd}")


def validation_summary(setting: dict, results: dict, i: int) -> dict:
    """
    One probe's validation summary for results.json: its setting, validation scores and training length, without
    test scores (only the selected probes get those).
    Input:
        setting: the probe's setting
        results: {name: [S, ...] tensor}, train_stack's results gathered in settings order (row i = settings[i])
        i: the probe's row
    Output:
        {"setting", "describe", "val": {"best_epoch", "last_epoch"}, "best_epoch", "epochs", "stopped_by"}
    Example:
        {"setting": {...}, "describe": "layer 6, raw, MLP[512], batch 256, lr 1e-03, dropout 0.75, wd 1e-03",
         "val": {"best_epoch": 0.6932, "last_epoch": ...}, "best_epoch": 30, "epochs": 51,
         "stopped_by": "early_stopping"}
    """
    return {"setting": {**setting, "hidden_layers": list(setting["hidden_layers"])}, "describe": describe(setting),
            "val": {"best_epoch": float(results["best_val"][i]), "last_epoch": float(results["last_val"][i])},
            "best_epoch": int(results["best_epoch"][i]), "epochs": int(results["epochs"][i]),
            "stopped_by": "early_stopping" if results["stopped"][i] else "max_epochs"}
