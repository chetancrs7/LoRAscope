# Limitations

What LoRAscope 0.1.0 does not do, and what its results do not show. It is research infrastructure, and not ready for
production.

## Licence

- **The weights are CC BY-NC 4.0,** for non-commercial use only. That includes everything that contains them, such as the
  SavedModels in `outputs/serving/`. LoRAscope's own code is MIT.
- **LoRAscope does not redistribute the weights.** You have to download and convert them yourself
  ([reproduction.md](reproduction.md#prerequisites)).

## Data

- **Five people per condition:** three for training, one for validation and one for testing. The results show what an
  adapter does inside the network. They say nothing about a population, a disease or a diagnosis.
- **One adapter per condition, with one seed.** How much a result depends on the seed was not measured.
- **Labels and recordings coincide** in `eeg_rest_pd` and `fnirs_walking`, and for the label `rest` in `meg_motor_skill`. A probe that reads the label there may only
  recognise the recording.
- **The DVC remote is a folder on the maintainer's machine.** On another one, `dvc pull` finds nothing, and `make data-all`
  has to download 4 GB from OpenNeuro. [data.md](data.md#limitations) lists more.

## Modalities

| Modality | Encoder | Data and a trained adapter |
|---|---|---|
| EEG | yes | `eeg_oddball`, `eeg_rest_pd` |
| MEG | yes | `meg_motor_skill` |
| iEEG | yes | `ieeg_visual` |
| fNIRS | yes | `fnirs_walking` |
| fMRI | yes, but never run on a recording | no |

Only XTiny, the smallest of the released models, was ported and tested.

## Encoder port

- **It is a port by hand, not the original.** `make parity` compares it with 21 fixtures from PyTorch, with a limit of 1e-4
  for the output and every block. The inputs of the fixtures are random signals, not recordings.
- **The fixtures were computed in float32 on the CPU.** The original uses bfloat16 for attention on recent GPUs, and its outputs
  then differ from this port by about 0.02.
- **Other GPUs and versions** of TensorFlow were not tested. The measurements come from one RTX 4050 Laptop and TensorFlow
  2.22.

## Probes

- **Linear probes are diagnostic, not causal.** A label that can be read from a layer need not be used by the encoder.
- **CKA depends on the windows.** Compare only values from the same windows and settings.
- **Ablation is local.** It switches off one block's adapter while the others stay, so the effects do not add up. It is off
  by default, because it needs another pass for every block.
- **No significance tests.** Small differences between layers or adapters may not hold for other windows.

[probes.md](probes.md#limitations) explains these points.

## Deployment

- **For one person on one machine.** No service has a login that protects it, so the ports are only open to this machine.
- **MLflow uses SQLite** with a single worker.
- **The encoder is in memory twice,** in TensorFlow Serving and in the API.
- **Probes run one after another** in the API, and a request cannot be cancelled.
- **Platform:** the stack was tested with Docker Desktop on Windows with WSL2. Linux without Docker Desktop and macOS
  were not tested.

[deployment.md](deployment.md#limitations) has more.

## Continuous integration

CI has no GPU, weights or recordings, so it cannot verify parity with PyTorch, training on a GPU or the running
stack. A workflow for a self-hosted GPU machine exists, but no such machine is registered.
[ci.md](ci.md#what-ci-cannot-verify) has the full list.

## Not compared with published results

There is no benchmark, and no comparison with other adaptation methods, models or papers. The losses in
[training.md](training.md#results) can only be compared with the frozen encoder and a mean guess.

## What could come next

Ideas for a version 0.2, not promises:

- several seeds and more people per condition, to see which findings hold
- an fMRI condition
- the larger released models
- adapters trained for a task, next to those trained by reconstruction
- a published copy of the trained adapters, if the weights' licence allows it
- a login and a database server for the stack
