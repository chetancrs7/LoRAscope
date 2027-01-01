# Training adapters

`lorascope.training` trains one LoRA adapter per condition and records every run with MLflow.

```bash
make config-check CONDITION=eeg_rest_pd            # prints the resolved settings
make train-smoke                                   # 20 steps on the smallest condition
make train CONDITION=eeg_rest_pd                   # a full run
make train CONDITION=eeg_rest_pd ARGS="seed=1 lr=3e-4"
```

`make train` runs `python -m lorascope.training.train -c configs/train/<condition>.yaml`, which
accepts settings after the file name. It stops if there is no GPU, unless `--cpu` is given.

| File | Contents |
|---|---|
| `config.py` | composes the settings with Hydra and checks them with Pydantic |
| `objectives.py` | masked reconstruction, the auxiliary head, the order of batches |
| `trainer.py` | the training loop, evaluation, checkpoints and resuming |
| `callbacks.py` | logging, probes and checkpoints |
| `tracking.py` | runs, metrics, artifacts and the registry in MLflow |
| `mlflow_flavour.py` | the format in which MLflow stores adapters |
| `train.py` | the command |

## Settings

A run combines three files: `configs/data/<condition>.yaml`, `configs/lora/<condition>.yaml` and
`configs/train/<condition>.yaml`. The last one builds on `configs/train/base.yaml` and sets only
the batch size and the number of steps.

| Condition | Batch size | Steps | GPU memory | Time per step |
|---|--:|--:|--:|--:|
| `eeg_oddball` | 32 | 2,000 | 0.4 GiB | 0.17 s |
| `eeg_rest_pd` | 16 | 1,000 | 1.1 GiB | 0.3 s |
| `ieeg_visual` | 16 | 1,000 | 0.7 GiB | 0.3 s |
| `fnirs_walking` | 4 | 1,000 | 1.5 GiB | 0.35 s |
| `meg_motor_skill` | 1 | 1,000 | 2.4 GiB | 0.4 s |

Measured on a laptop RTX 4050 with 6 GB. MEG windows have 4,352 tokens, hence the batch size
of 1. A batch of 2 fits as well (4.2 GiB), but takes four times as long.

Use the GPU for one program at a time. TensorFlow reserves most of its memory, so a second run or
test then crashes, and can take the first one with it.

- Settings are changed with `name=value`, nested ones with dots: `lora.rank=4`,
  `objective.mask_ratio=0.5`, `'aux_head={lr: 1e-3}'`.
- Unknown names and invalid values are errors. So is `precision=mixed_float16`, because the
  encoder does not support it.
- `base.yaml` also works by itself, with `condition=<name>`. Hydra cannot use a setting such as
  `${condition}` to choose files, so `load_config` turns `condition=<name>` into the choice of
  the data file, and the other settings follow from that.

`config_hash` is the SHA-256 of all settings that influence the adapter. Paths and the sections
`tracking` and `probes` are left out. Two runs with the same hash, code, data and encoder weights give the same
adapter.

## Objective

**Masked reconstruction:** 35% of the tokens of each window are hidden, and the adapted encoder
has to make up for them. A token is one time patch of one channel. With the strategy
`contiguous_blocks`, whole runs of up to 4 patches are hidden, so that the answer cannot simply
be read from the neighbouring patches. `random` hides single tokens.

| `objective.space` | The adapted encoder's output for hidden tokens is compared with |
|---|---|
| `latent_space` (default) | the frozen encoder's output for the complete window |
| `input_space` | the hidden signal, through a linear map that is fitted once and then frozen |

- **Hidden patches are set to zero,** which is the median of the scaled signals. There is no
  learned mask token, because only LoRA matrices may be trained, and the released weights do not
  contain one.
- **Why not a classifier?** Labels would push the adapter towards whatever separates a few
  classes in three training subjects, such as their head movements. The later analysis would then
  show the task instead of the condition. Reconstruction needs no labels and involves every
  token.
- **The auxiliary head** (`aux_head`, off by default) is a linear classifier on the mean output
  token. It only shows how well the labels can be read from the output during training. It has its
  own optimizer, and no gradient flows from it to the adapter. Do not use its scores to choose
  adapters: validation has a single subject.

The validation loss uses the same masks at every evaluation. Its value at step 0 is that of the
frozen encoder, so it shows what the adapter adds.

## Results

Validation losses of one run per condition, with the settings in `configs/train/`, seed 42 and the
code of commit `281709f`. The mean guess always answers with the mean output for the hidden tokens.

| Condition | Steps | Before training | Mean guess | After training | Time |
|---|--:|--:|--:|--:|--:|
| `eeg_rest_pd` | 1,000 | 1.872 | 1.301 | 0.673 | 5.8 min |
| `eeg_oddball` | 2,000 | 1.607 | 0.962 | 0.628 | 10.7 min |
| `fnirs_walking` | 1,000 | 0.775 | 0.715 | 0.306 | 7.2 min |
| `ieeg_visual` | 1,000 | 1.716 | 0.773 | 0.447 | 6.3 min |
| `meg_motor_skill` | 1,000 | 1.894 | 1.312 | 0.595 | 13.3 min |

- **Weak evidence:** each condition has a single validation subject, who is not in the training
  data, and a single seed. A lower loss does not prove a better adapter.
- **Length of the runs:** all five losses are flat at the end. The learning rate falls to zero by
  then, so this does not show whether longer runs would help.
- **Between conditions,** the losses cannot be compared, because the targets vary by different
  amounts. Compare each one with its mean guess.

## What is recorded

| In MLflow | Contents |
|---|---|
| Parameters | every resolved setting, with dotted names |
| Tags | `config_hash`, `encoder_sha`, `dataset_id`, `git_commit`, `git_dirty`, `adapter_name`, `adapter_params`, `adapter_bytes`, `registered_version` |
| Metrics per step | `train_loss`, `lr`, `grad_norm` (before clipping) |
| Metrics per evaluation | `val_loss`, and `aux_head_accuracy` and `aux_head_auc` if enabled |
| Metrics per probed step | `probe/...`, described in [probes.md](probes.md#metrics) |
| Final metrics | `initial_val_loss`, `final_val_loss`, `final_loss`, `final_step` |
| Artifacts | `config.yaml`, the folder `adapter/` of about 200 KB, and `probes/`, about 100 KB per probed step |

Recordings and encoder weights are never logged. `mlruns/` and `outputs/` are not in Git. View
the runs with:

```bash
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri file:./mlruns
```

- **File store:** MLflow 3.19 refuses `file:./mlruns` unless `MLFLOW_ALLOW_FILE_STORE` is set,
  because it no longer develops that format. The training code sets the variable itself. To use a
  database instead, set `tracking.tracking_uri=sqlite:///mlflow.db`. The tests cover both.
- **Telemetry:** MLflow reports usage statistics to its developers by default.
  `lorascope.training` turns that off, unless `MLFLOW_DISABLE_TELEMETRY` is already set.

## From training to serving

1. **Training** writes the adapter to `<checkpoint_dir>/adapter/`.
2. **Logging** copies that folder to the run's artifacts.
3. **Registration** adds a version of the model `lorascope-<condition>` and points the alias
   `newest` to it. `tracking.extra_aliases` sets further aliases.
4. **Probes, the API and the deployment** load an adapter by its alias:

```python
from lorascope.lora import apply_adapter
from lorascope.training.mlflow_flavour import load_model

adapter = load_model("models:/lorascope-eeg_rest_pd@newest")
adapted = apply_adapter(encoder, adapter)
```

The folder is the result, and the alias is a movable label that says which version to use. To
promote an adapter, move an alias. TensorFlow Serving serves the version with the alias `champion`, and
this command sets the alias and updates what is served
([deployment.md](deployment.md#promote-an-adapter)):

```bash
make promote ADAPTER=lorascope-eeg_rest_pd VERSION=3
```

The Docker stack has its own MLflow server. Train with
`ARGS="tracking.tracking_uri=http://localhost:5000"` to log to it.

The alias is called `newest` and not `latest`, because MLflow reserves that name.
`make train-smoke` uses the model name `lorascope-smoke`, so it never moves these aliases.

## Reproducing a run

1. `git checkout <git_commit>`. The tag `git_dirty` must be `false`, otherwise the code of the
   run was never committed.
2. `dvc pull`
3. Download `config.yaml` from the run, and train with a new folder:

   ```bash
   python -m lorascope.training.train -c config.yaml checkpoint_dir=outputs/checkpoints/again
   ```

4. Compare the printed `config_hash` and metrics with those of the run. The hash must be equal, and the metrics must agree
   within the [tolerance](reproduction.md#check-the-result).

[reproduction.md](reproduction.md) has more detail, the expected values of all runs, and a checklist.

The seed determines the initial A matrices, the batches, the masks and the dropout.
TensorFlow is switched to deterministic operations. If a GPU operation has no deterministic
version, TensorFlow raises an error. The tests run the smoke training twice, as separate programs
with `TF_DETERMINISTIC_OPS=1`, and require identical values for every metric. Another GPU model or
another version of TensorFlow can still give slightly different numbers.

## Checkpoints and resuming

```text
outputs/checkpoints/<condition>/<date>-<time>/
├── last_step               step, MLflow run, config_hash and metrics of the newest checkpoint
├── step_000500/            the adapter and the optimizer's state
├── step_001000/
└── adapter/                the final adapter, in MLflow's format
```

- A checkpoint is written every `save_every_steps` steps and at the end. `keep_last_k` limits how
  many are kept.
- **To resume,** give the folder of the interrupted run:

  ```bash
  make train CONDITION=eeg_rest_pd ARGS="checkpoint_dir=outputs/checkpoints/eeg_rest_pd/<date>-<time>"
  ```

- The settings must be the same, otherwise it is an error.
- The result is identical to that of a run without interruption. The optimizer, the dropout and
  the order of batches continue where they were.
- The same MLflow run continues. Steps after the last checkpoint are computed again, but metrics
  that were already logged are not logged twice. The same holds for probes.
- Resuming a finished run trains nothing and registers no new version.

## The MLflow flavour

MLflow calls a model format a "flavour". An adapter is neither a Keras model nor able to predict
by itself, so `lorascope.lora` is a flavour of its own. A model is this folder:

| File | Contents |
|---|---|
| `adapter.json`, `weights.npz` | what `LoRAAdapter.save` writes; see [lora.md](lora.md#adapter-files) |
| `flavour_config.json` | the encoder's SHA-256 and modality |
| `MLmodel` | MLflow's description, which names the loader |

- **Pattern:** `save_model` writes the files and calls `mlflow.pyfunc.add_to_model` with
  `loader_module="lorascope.training.mlflow_flavour"`. MLflow then calls `_load_pyfunc` of that
  module. The usual alternative, `log_model(python_model=...)`, stores a pickled Python object,
  which breaks easily when versions change.
- **Loading:** `load_model` returns the `LoRAAdapter`. It accepts a folder or any MLflow address.
  `mlflow.pyfunc.load_model(...).get_raw_model()` returns the same adapter.
- **Prediction:** `predict` raises `NotImplementedError`. It would need the encoder, which is not
  part of the model. Phases 8 and 9 load the encoder once and apply adapters to it.
- **Dependencies:** loading imports neither Hydra nor the training code.

## Probes and other callbacks

Every 200 steps and after the last one, `MechanisticProbeCallback` compares the adapted encoder with
the frozen one and logs the result to the same run. [probes.md](probes.md) explains the probes and
their settings. They never change the training: a run with `probes.enabled=false` gives exactly the
same adapter. The times in [Results](#results) are from runs without probes. Each probed step adds 1
to 20 seconds, depending on the condition, and the first one up to 10 more.

`run_training(config, extra_callbacks)` accepts further callbacks. A `Callback` has the methods
`on_train_begin`, `on_step_end`, `on_eval_end` and `on_train_end`. It finds the frozen encoder in
`self.trainer.encoder`, the adapted one in `self.trainer.adapted` and the windows in
`self.trainer.dataset`. The MLflow run is active whenever a callback is called.
