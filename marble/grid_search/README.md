# Grid search of MARBLE probes

## Workflow

| Step | Command | Output |
|---|---|---|
| 1. Download the task data (if not present) | `python download.py <dataset>` | `data/<dataset>/` |
| 2. Cache the encoder's features | `python -m marble.grid_search.extract` | `<features>/<task>/<encoder>/` |
| 3. Grid-search the probes | `python -m marble.grid_search.run` | `results.json`, `curves.pt`, `marble_config.yaml` |
| 4. Optional: train and test `marble_config.yaml` with MARBLE | `python cli.py fit` / `test` | MARBLE's test scores |

Run every command from the MARBLE root, in MARBLE's environment (see Getting Started in the main README).

### 1. Download the task data if not present

```bash
python download.py GS          # also GTZAN, EMO, Chords1217, MTT, MTG
```

### 2. Cache the encoder's features

Each task has one probe config per encoder architecture, e.g. `configs/probe.UMT.<task>.yaml`. 
`pre_trained_folder` is left empty, so one config serves every checkpoint of that architecture. Its probe settings (layer
input, decoder, optimizer, schedule) are placeholders that the grid search replaces. `--pre_trained_folder` is
the checkpoint's encoder folder (`config.json` + `model.safetensors`); for example, see
[Representation probing (MARBLE)][umt-export] in the UMT README for how to export one. 

[umt-export]: https://github.com/guozixunnicolas/Universal-Music-Transcription/blob/per_dataset_max_passes/README.md#representation-probing-marble

```bash
# clip-level tasks: GS, GTZANGenre, EMO, MTT, MTGTop50, MTGGenre, MTGInstrument, MTGMood
python -m marble.grid_search.extract -c configs/probe.UMT.GS.yaml --pre_trained_folder <encoder folder> \
    --out <features>/<task>/<encoder>
# frame-level tasks: Chords1217, GTZANBeatTracking
python -m marble.grid_search.extract -c configs/probe.UMT.Chords1217.yaml --pre_trained_folder <encoder folder> \
    --per_frame --out <features>/<task>/<encoder>
```

- The feature folder holds the features, `meta.json` (encoder, clip counts, MARBLE commit, timing) and
  `config.yaml`: the probe config as used, with `pre_trained_folder` filled in. 
- `--out` must not exist. The cache is written to `<out>.partial` and renamed when every split is done.

### 3. Grid-search the probes

```bash
python -m marble.grid_search.run --cached_feature_dir <features>/<task>/<encoder> \
    --grid configs/grid_search/jukemir.yaml --out <results>/<task>/<encoder>/jukemir
```

`configs/grid_search/jukemir.yaml` is JukeMIR's grid (Castellon et al., ISMIR 2021) restricted to probes MARBLE
can train: no z-scored features (MARBLE has no feature standardisation) and no linear probes (every MARBLE config
uses an MLP with one hidden layer of 512). 

| Setting | Values |
|---|---|
| layer | every layer on its own (LayerSelector), and MARBLE's learned LayerWeightedSum over all layers |
| probe | MLP with one hidden layer of 512 |
| batch size | 64, 256 |
| learning rate | 1e-5, 1e-4, 1e-3 |
| dropout | 0.25, 0.5, 0.75 |
| weight decay | 0, 1e-4, 1e-3 |

The results folder holds:

- `results.json`: the winner over all probes and per layer choice under two test protocols, each with its setting,
  validation and test scores, plus every probe's validation summary.
  - `last_epoch`: each probe is tested at its last epoch, as MARBLE tests its latest checkpoint. Report this one.
  - `best_epoch`: each probe is tested at its best validation epoch.
- `curves.pt`: every probe's validation curve.
- `marble_config.yaml`: the `last_epoch` winner as a MARBLE probe config, which `cli.py` runs as it is (step 4). It
  is the feature folder's `config.yaml` with the winner's layer input, decoder, optimizer, learning-rate schedule,
  batch size (as `accumulate_grad_batches` on one GPU) and epochs.

Frame-level tasks take hours. Split the grid by layer into several grid files, each a copy of `jukemir.yaml` with
`layer` set to a list (for example `[0, 1, 2, 3, 4, 5, 6]`, and `[20, 21, 22, 23, 24, weighted_sum]` for the last
one), and run them on separate GPUs. Each shard writes its own `marble_config.yaml`: use the one whose header has
the highest validation score.

### 4. Optional: train and test the config with MARBLE

```bash
python cli.py fit  --config <results>/<task>/<encoder>/jukemir/marble_config.yaml
python cli.py test --config <results>/<task>/<encoder>/jukemir/marble_config.yaml   # the newest checkpoint of the fit
```

- MARBLE encodes the audio again in every epoch, so one run costs (training + validation encoding) × epochs:
  minutes for GTZANGenre and EMO, hours for GS, MTT, GTZANBeatTracking and Chords1217, and one to three days for
  each MTG task.
- `test` loads the newest checkpoint in the ModelCheckpoint `dirpath`. Give runs that overlap in time (for example
  several seeds, `--seed_everything <seed>`) their own `dirpath`.
- Expect the scores to differ from the grid's by seed noise, since MARBLE draws its own initial weights, data order
  and dropout masks. Expect them slightly lower on average too: the grid's score is that of the best of 1,404 probes
  on validation, which is partly luck.