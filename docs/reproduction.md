# Reproduction

How to run LoRAscope from end to end, how to repeat an MLflow run, and how to tell whether that worked.

- [What determines a run](#what-determines-a-run)
- [Prerequisites](#prerequisites)
- [The demo](#the-demo)
- [Repeat a run](#repeat-a-run)
- [Check the result](#check-the-result)
- [Repeat only the probes](#repeat-only-the-probes)
- [Without Docker](#without-docker)
- [What cannot be repeated exactly](#what-cannot-be-repeated-exactly)
- [What was tested](#what-was-tested)
- [Checklist](#checklist)

## What determines a run

| Part | Where it is recorded |
|---|---|
| Code | The tag `git_commit`. `git_dirty` must be `false`, otherwise the code was never committed |
| Settings, including the seed | The artifact `config.yaml`, and its hash in the tag `config_hash` |
| Data | `dvc.lock` in that commit, and the tag `dataset_id` |
| Encoder weights | The tag `encoder_sha`: the SHA-256 of the released `model.safetensors` |

If all four are equal, the numbers agree within the [tolerance](#check-the-result). `config_hash` covers what determines the adapter. It leaves
out paths, the MLflow server and the settings of the probes, so compare `probes` in `config.yaml` too before you compare
probe metrics.

## Prerequisites

- **Linux or WSL2,** with Python 3.12 and about 40 GB of free disk space: 13 GB for the data and DVC's cache,
  9 GB for the Docker images, and the rest for the two Python environments
- **[The Python environment](../CONTRIBUTING.md#set-up)** of LoRAscope
- **Docker with Compose 2.24 or newer,** for the demo
- **A GPU is optional.** Without one, add `--cpu` to the training command.

### The weights

LoRAscope does not redistribute the model weights, which are CC BY-NC 4.0: for non-commercial use only. Download and convert
them once. The conversion needs PyTorch, in an environment of its own:

```bash
mkdir -p ~/refs/weights && cd ~/refs
git clone https://github.com/facebookresearch/universal-brain.git
git -C universal-brain checkout 57091e4458ab1a97f2507bd05e66a4dfb182b212
git -C universal-brain rev-parse HEAD > universal-brain.pin

python3.12 -m venv ref-torch && source ref-torch/bin/activate
pip install -e ./universal-brain
hf download facebook/universal-brain-xtiny --revision 70e666113005cfc2af033b4c4fab898e396c9216 \
  --local-dir weights/universal-brain-xtiny
{ echo "hf_revision: 70e666113005cfc2af033b4c4fab898e396c9216"
  echo "model.safetensors sha256: $(sha256sum weights/universal-brain-xtiny/model.safetensors | cut -d' ' -f1)"
} > weights.meta.txt

cd <your clone of lorascope>
python scripts/reference/dump_weights.py
```

- **The hash** in `~/refs/weights.meta.txt` must be
  `57b0999d1c163b94de88ecc70562335cf16bbb06eb00045925e2d22d3e54a304`.
- **The result** is `~/refs/weights/universal-brain-xtiny-npz/encoder.npz`, 186 MB. The script also downloads brain atlases to
  `~/refs/atlases`, about 760 MB.
- **Both text files are needed.** Every adapter records which weights it belongs to, and training reads that from
  `weights.meta.txt` and `universal-brain.pin`.
- Activate LoRAscope's own environment again afterwards.

### The data

```bash
make data-all      # downloads 4 GB from OpenNeuro, then computes for about 5 minutes
make data-check
```

On the maintainer's machine, `dvc pull` fetches the finished tensors instead. The DVC remote is a local folder, so this
works nowhere else. The demo only needs the two EEG conditions:

```bash
dvc pull data/manifest.json data/processed/eeg_rest_pd data/processed/eeg_oddball
```

## The demo

```bash
cp .env.example .env    # edit it if the weights are not in ~/refs/weights, or a port is taken
make demo
```

| Step | What happens |
|--:|---|
| 1 | Checks Docker, the environment, the weights and the data |
| 2 | `make docker-up` builds the images and starts the stack |
| 3 | Waits until the API has reached MLflow, the data and the weights |
| 4 | Trains an adapter on `eeg_rest_pd` for 100 steps on the CPU, with probes at steps 50 and 100 |
| 5 | `make promote` gives it the alias `champion`, and TensorFlow Serving loads it |
| 6 | Runs `scripts/smoke_test.sh` |
| 7 | Asks the API for the CKA with the frozen encoder, for the run's probes, and for a comparison with another EEG adapter if MLflow has one |
| 8 | Prints a summary and the addresses |

Any failure stops the demo with an exit code other than 0, and names the step.

**The stack keeps running** afterwards, so that you can look at MLflow, Grafana and the API. There are two ways to stop it:

| Command | Stack | `outputs/demo/` |
|---|---|---|
| `make demo`, and later `make docker-down` | keeps running until then | kept |
| `make demo`, and later `make demo-teardown` | keeps running until then | deleted |
| `DEMO_TEARDOWN=1 make demo` | stopped at the end, if the demo passes | kept |

MLflow's runs and adapters in `outputs/mlflow/` survive all three.

| File in `outputs/demo/` | Contents |
|---|---|
| `run_id.txt` | the MLflow run |
| `train.json`, `train.log` | the result of the training, and its log |
| `smoke.log` | the output of the smoke test |
| `cka.json` | CKA between the frozen and the adapted encoder, for every pair of layers |
| `run_probes.json` | the probes that the training logged |
| `adapters.json` | the adapters that the API found |
| `compare.json` | the comparison with another adapter, if there is one |

**Time** on a laptop with an AMD Ryzen 7 7735HS, without its GPU:

| Part | Images to build | Images already built |
|---|--:|--:|
| Checks, build and start | 4:01 | 1:16 |
| Training | 5:06 | 4:58 |
| Promotion, smoke test, questions to the API | 0:53 | 0:54 |
| Stopping the stack (`DEMO_TEARDOWN=1`) | - | 0:06 |
| **Total** | **10:00** | **7:14** |

In the first column, Docker had already downloaded the base images and Python packages. The very first time takes longer.

**Why 100 steps?** The learning rate rises during the first 50 steps, so a shorter run would hardly change the encoder.

The demo's adapter is called `lorascope-demo`, so it never replaces the newest real adapter of the condition. The demo's run
on a machine with a GPU uses the CPU as well.

## Repeat a run

1. **Open the run.** In MLflow (<http://localhost:5000>, or `mlflow ui` as in [training.md](training.md#what-is-recorded)),
   note the tags `git_commit`, `git_dirty` and `config_hash`, and the metric `final_val_loss`.
2. **Get the code and the data of that commit:**

   ```bash
   git checkout <git_commit>
   make data-all    # or dvc pull, on a machine with the DVC remote
   ```

   Do not skip this. Later versions can refuse older settings: 0.1.0 does not read the `config.yaml` of the runs from
   `281709f8c4`, for example.

3. **Get its settings.** Download `config.yaml` from the run's artifacts. It holds every setting, resolved, so the command line
   of the run is not needed. The parameters show the same values.
4. **Train again** in a new folder:

   ```bash
   python -m lorascope.training.train -c config.yaml checkpoint_dir=outputs/checkpoints/again \
     tracking.tracking_uri=file:./mlruns
   ```

   Add `--cpu` if the run used a CPU. `config.yaml` also holds the path of the weights and the address of MLflow, so on
   another machine also set `encoder_weights=$HOME/refs/weights/universal-brain-xtiny-npz/encoder.npz`.
5. **Compare** as described in the next section.

To log to the stack, run `make docker-up` first, and set `tracking.tracking_uri=http://localhost:5000`.

For the demo's run, the settings can also be written out, because they differ little from the files in `configs/train/`:

```bash
python -m lorascope.training.train -c configs/train/eeg_rest_pd.yaml --cpu condition=eeg_rest_pd \
  max_steps=100 probes.every_n_steps=50 tracking.register_name=lorascope-demo
```

## Check the result

1. **The printed `config_hash` must be equal.** If it is not, a setting differs, and the numbers cannot be compared.
2. **The losses and probes must agree** within the tolerance for the machine:

| Repeated on | Tolerance for losses and probe metrics | Largest difference that was measured |
|---|--:|--:|
| the same GPU | 0 | 0 (losses) |
| a CPU | 1e-4 | 3.6e-7 (losses), 2.3e-6 (probes) |
| a GPU instead of a CPU | 1e-4 | 3.6e-7 (losses), 2.2e-6 (probes) |

- **GPU:** the real run `4a0e8b90`, trained again for 1000 steps from its own commit and `config.yaml`, gave the same
  `initial_val_loss` and `final_val_loss` to the last digit.
- **CPU:** the order in which threads add numbers up is not fixed, so the last digits vary. The demo's run was repeated with 16,
  10 and 4 processor threads, and on the GPU. The losses and probes of every step were compared.
- **The tolerance is wider than the differences,** because all of them come from one laptop, with an AMD Ryzen 7 7735HS and an RTX
  4050. Other hardware was not measured. A larger difference than 1e-4 suggests that something else differs.

Compare probe metrics at the same step, for example `probe/cka/output` at step 100.

### Expected values

| Adapter | Run | `git_commit` | `config_hash` | Steps | On | `initial_val_loss` | `final_val_loss` |
|---|---|---|---|--:|---|--:|--:|
| `demo-eeg_rest_pd` | `c0b11eba` | `c5bb9b596e` | `54cc890fd683` | 100 | CPU | 1.872020 | 1.575654 |
| `eeg_oddball-r8-a16.0-s42` | `82f6bf52` | `281709f8c4` | `c297d15d430b` | 2000 | GPU | 1.607004 | 0.628363 |
| `eeg_rest_pd-r8-a16.0-s42` | `4a0e8b90` | `281709f8c4` | `d1e4dd05a66b` | 1000 | GPU | 1.872020 | 0.673105 |
| `fnirs_walking-r8-a16.0-s42` | `9aca1d90` | `281709f8c4` | `44e44c51aec3` | 1000 | GPU | 0.775377 | 0.306228 |
| `ieeg_visual-r8-a16.0-s42` | `05821b2e` | `281709f8c4` | `601e4dfb2885` | 1000 | GPU | 1.716312 | 0.446618 |
| `meg_motor_skill-r8-a16.0-s42` | `167649b9` | `281709f8c4` | `bd6cf9ccb896` | 1000 | GPU | 1.894164 | 0.594961 |
| `smoke-eeg_rest_pd-s42` | `257dc486` | `281709f8c4` | `dca162c4df21` | 20 | GPU | 1.872020 | 1.832066 |

The demo's run is `c0b11eba52fa4daa8367e45d636cd208`. IDs and hashes are shortened here. All seeds are 42. At step
100 of the demo, `probe/cka/output` is 0.990115 and `probe/procrustes_relative/output` is 0.091914. The other runs were trained
before the probes existed.

The MLflow store is not published, because `mlruns/` and `outputs/` are not in Git. These values are what you can compare with.

## Repeat only the probes

With an adapter that exists already, from the API or on the command line:

```bash
python -m lorascope.probes.run --adapter models:/lorascope-demo@newest --condition eeg_rest_pd --cpu \
  tracking.tracking_uri=http://localhost:5000
```

- **Without the last line,** the command looks for the adapter in `./mlruns`. `--adapter` also takes the folder of an adapter.
- **It prints the same metrics** as the last probed step of the training, without the prefix `probe/`, and rounded to 6
  digits.
- **`POST /probes/cka`** of the API ([api.md](api.md#probes)) chooses the windows by its own seed, so its values differ
  slightly from those of the training. They are repeatable, too.

## Without Docker

Everything but the deployment works without it. Training logs to `./mlruns` by default:

```bash
make train CONDITION=eeg_rest_pd ARGS="--cpu max_steps=100 tracking.register_name=lorascope-demo"
make probe CONDITION=eeg_rest_pd ADAPTER=models:/lorascope-demo@newest ARGS=--cpu
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri file:./mlruns
```

`make api` starts the analysis API ([api.md](api.md#run-it)).

## What cannot be repeated exactly

- **Times,** and everything that contains one: run IDs, dates and folder names
- **Numbers on other hardware.** Another CPU or GPU, or another version of TensorFlow, can round differently.
- **The original model's GPU outputs.** Its attention uses bfloat16 there, and this port float32.
- **The Docker images.** Their Python packages and base images are pinned, but system packages come from the
  distribution at build time.
- **The data, should OpenNeuro change.** The dataset versions are pinned, and DVC would notice a difference.

## What was tested

On 2027-01-01, in Ubuntu 24.04 under WSL2 with Docker Desktop:

| What | How |
|---|---|
| `make demo` in a new clone, without any earlier run | Passed: run `c0b11eba` |
| `DEMO_TEARDOWN=1 make demo`, with the adapters of the table above in MLflow | Passed, including the comparison with `lorascope-eeg_rest_pd` |
| `make demo-teardown` | Stops the stack and deletes only `outputs/demo/` |
| `make test-e2e` against the running stack, including the check of the demo's results | 7 tests passed |
| Converting the weights with `dump_weights.py` into an empty folder | The same `encoder.npz`, byte by byte |
| `dvc pull` in a new clone | Works on the maintainer's machine, and nowhere else |
| The repeated runs under [Check the result](#check-the-result) | The differences listed there |

**Not tested,** or not from beginning to end:

- **A second machine.** Both clones used the Python environment, the weights and the DVC remote of the same laptop.
- **Downloading the weights and installing PyTorch** with exactly the commands above. Both were done once, when the
  project began, with `uv` instead of `pip`. The conversion was tested with PyTorch 2.14.1, and `pip` may install a newer one.
- **The download from OpenNeuro** was not repeated for this release. `make data-all` ran when the pipeline was made.
- **macOS, and Linux without Docker Desktop.** The image of TensorFlow Serving and the pinned Python packages are for Linux on
  x86-64.

## Checklist

- [ ] `git status` is clean, and `git rev-parse HEAD` is the run's `git_commit`
- [ ] The run's `git_dirty` is `false`
- [ ] `make data-check` succeeds
- [ ] The hash in `~/refs/weights.meta.txt` is the run's `encoder_sha`
- [ ] The printed `config_hash` is the run's
- [ ] `initial_val_loss` agrees: the data, the weights and the masks are right
- [ ] `final_val_loss` agrees within the tolerance: the training is right
- [ ] `probe/cka/output` at the last step agrees within the tolerance
