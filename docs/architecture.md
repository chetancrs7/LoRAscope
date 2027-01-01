# Architecture

LoRAscope loads the released weights of a brain foundation model into a TensorFlow encoder.
It attaches LoRA adapters to the attention layers and trains them on public recordings. The
probes compare the network's internal representations before and after adaptation, and an
HTTP API makes the results available. TensorFlow Serving serves one adapted model for inference. Each
stage has its own package under `src/lorascope/`.

## Overview

```text
data         OpenNeuro ──► DVC: download, preprocess, split, tensorize, manifest ──► data/
                                                                                       │
             released PyTorch weights ──► encoder.npz in ~/refs/weights                │
                                               │                                       │
                                               ▼                                       ▼
training     frozen encoder + LoRA matrices ──► training, with probes of the adapted encoder
                                                   │ runs, metrics, adapters
                                                   ▼
registry     mlflow :5000    lorascope-<condition>, with the aliases newest and champion
                │                                                │
                │ make promote: a SavedModel                     │ adapters, by name and alias
                │ with the adapter in it                         │
                ▼                                                ▼
           ┌─ inference plane ──────────────┐   ┌─ analysis plane ───────────────────────┐
signal ───►│ tfserving :8501                │   │ lorascope-api :8000                    │◄─── condition name
           │ encoder_base, encoder_champion │   │ encoder and adapters as Python objects │
tokens ◄───│ final outputs only             │   │ reads the recordings from data/        │───► activations,
           └───────────────┬────────────────┘   └───────────────────┬────────────────────┘     attention, probes
                           │ metrics                                │ metrics
                           ▼                                        ▼
monitoring   prometheus :9090 ──► grafana :3000
```

The left plane answers quickly and only returns the final output. The right one can look inside the network, and is for
analysis. [deployment.md](deployment.md#two-planes) explains why they are separate.

## Reading guide

| Topic | Document |
|---|---|
| Run everything once, and repeat a run | [reproduction.md](reproduction.md) |
| What the results do not show | [limitations.md](limitations.md) |
| Data: conditions, preprocessing, splits, licences | [data.md](data.md) |
| LoRA: layers, scaling, targets, adapter files | [lora.md](lora.md) |
| Training: objective, settings, results, MLflow | [training.md](training.md) |
| Probes: what they measure, results, metrics | [probes.md](probes.md) |
| API: endpoints, examples, errors | [api.md](api.md) |
| Deployment: the Docker stack, promotion, metrics | [deployment.md](deployment.md) |
| CI: what it checks and what it cannot check | [ci.md](ci.md) |
| Contributing: set-up, tests, adding probes and conditions | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| History: what each phase made and decided | [phase-log.md](phase-log.md), [bootstrap-report.md](bootstrap-report.md) |
| Releases: changes, and how to publish one | [CHANGELOG.md](../CHANGELOG.md), [release-notes.md](release-notes.md) |

The rest of this document describes the encoder in detail, and the other parts briefly.

## Encoder

`lorascope.encoder` is a TensorFlow port of the encoder of
[Universal Brain](https://github.com/facebookresearch/universal-brain) XTiny. The port was
written by hand and checked against the PyTorch original.

```python
from lorascope.encoder import Encoder

encoder = Encoder("/path/to/encoder.npz", modality="eeg")
tokens = encoder({"x": signal, "channel_positions": positions})  # (batch, tokens, 128)
```

One `Encoder` handles one modality. The five modalities share the transformer and have their
own input layers.

### From signal to tokens

One token covers one spatial patch and one time patch. Tokens are ordered by spatial patch,
then by time. The end of the signal is padded with zeros to a whole number of time patches.

| Modality | Sampling rate | Time patch | Spatial patch | Projection to 128 values |
|---|--:|--:|---|---|
| EEG | 200 Hz | 100 samples | one channel | 4 convolutions, then linear |
| MEG | 200 Hz | 100 samples | one channel | 4 convolutions, then linear |
| iEEG | 500 Hz | 250 samples | one channel | 4 convolutions, then linear |
| fNIRS | 5 Hz | 10 samples | one (HbO, HbR) channel pair | linear |
| fMRI | 1 Hz | 2 samples | one of 407 brain areas | rank-64 map per area, then linear |

- **Convolutions:** kernels 9, 7, 3, 3; strides 5, 4, 2, 2; paddings 4, 3, 1, 1; 128 channels.
  Each is followed by group normalization (8 groups, epsilon 1e-5) and exact GELU.
- **fMRI input:** 91,282 grayordinates in CIFTI order, or the first 59,412 (cortex only). The
  areas are 360 cortical Glasser areas and 47 subcortical patches.

Three embeddings are then added to each token:

- **Time:** sines and cosines of the time in seconds at the centre of the patch.
- **Space:** sines and cosines of the channel's xyz position. A learned vector replaces them
  if the position is unknown (all zeros).
  - MEG adds a linear map of the sensor's direction and coil class.
  - iEEG and fNIRS add embeddings of the channel's brain regions and type. An iEEG channel
    with known regions but no position is placed at the mean centre of those regions.
- **Modality:** one learned vector.

A token is **invalid** if its channel is padding (all position columns are -0.1), if its
window is zero everywhere, if all its samples are flagged as padding, or if it is a
subcortical area without signal. Invalid tokens are never attended to, and their output is
zero.

### Expected inputs

The encoder does not filter or scale signals. These are the reference's conventions, from its
README. The data pipeline follows them, except where [data.md](data.md) says otherwise:

| Modality | Filters | Scaling | Window | Position |
|---|---|---|--:|---|
| EEG | band-pass 0.1–75 Hz, notch 50 and 60 Hz | robust per channel, clipped at ±20 | 8 s | MNI305, metres |
| MEG | as EEG | as EEG | 8 s | MNI305, metres, then direction and coil class |
| iEEG | band-pass 0.1–200 Hz, notch 50 and 60 Hz | as EEG | 8 s | head frame, **metres × 4.348** |
| fNIRS | band-pass 0.01–0.5 Hz | robust, clipped at ±5 | 16 s | midpoint of the pair, MNI305, metres |
| fMRI | detrended | z-scored per grayordinate | 16 s | none: the order of the grayordinates |

fNIRS and fMRI windows start 5 s after the stimulus window, because blood flow lags behind
neural activity.

### Transformer

Four learned register tokens are appended to the sequence, and removed from the output.
In between come 6 blocks of width 128:

```text
h   = x + attention(RMSNorm(x))
out = h + w2(silu(w1(RMSNorm(h))) * w3(RMSNorm(h)))
```

- **Attention:** 2 heads of 64 values, scaled by 1/sqrt(64), bidirectional. There are no
  biases, no dropout and no rotary embeddings.
- **Feed-forward network:** SwiGLU with 512 hidden values and no biases.
- **RMSNorm:** `x * rsqrt(mean(x²) + 1e-5) * scale`. One more follows the last block.

An encoder has 1.6 to 1.9 million parameters. The fMRI encoder has 45 million, almost all of
them in its per-area input projection.

### Modules

| File | Contents |
|---|---|
| `interface.py` | `Encoder`, the class that other packages use |
| `model.py` | `EncoderConfig` and `EncoderModel`, which joins all layers |
| `input_layers.py` | patches, projections, embeddings and token validity |
| `attention.py`, `block.py` | attention, feed-forward network, RMSNorm |
| `weight_mapping.py` | PyTorch name → TensorFlow variable |
| `weights.py` | reads the weights file and fills the model |

### Interface

| Method | Returns |
|---|---|
| `encoder(inputs)`, `encode(inputs)` | output tokens |
| `get_layer_activations(inputs, names)` | activations by name; `encoder.layer_names` lists the names |
| `get_attention_maps(inputs)` | attention probabilities per block, registers last |
| `lora_targets()` | the patch projection and the `wq`, `wk`, `wv` and `wo` layers of each block |
| `copy()` | an independent encoder with the same weights |
| `summary()` | architecture and parameter counts, as text |
| `save(path)`, `Encoder.from_savedmodel(path, modality)` | a SavedModel and back |

An encoder loaded from a SavedModel has no Keras layers, so its `lora_targets()` and `copy()`
raise an error.

## Weight transfer

PyTorch and TensorFlow are never installed together. A file connects the two environments:

1. In `ref-torch`, `scripts/reference/dump_weights.py` writes `encoder.npz` to `~/refs/weights/`.
   It holds the 140 checkpoint tensors under their PyTorch names, a JSON configuration, and
   the brain-atlas tables that the reference computes when it builds the iEEG and fMRI input
   layers. The script first checks that the tensors of the running reference equal the
   checkpoint.
2. In `dev-tf`, `weights.py` loads the file through `weight_mapping.py`. Linear kernels are
   transposed, and convolution kernels go from (out, in, width) to (width, in, out).

Loading fails if a tensor is left over, used twice or missing, or if a variable is not set.
A test also compares every variable with its tensor, and checks that the five modalities
together use the whole checkpoint.

## Parity with PyTorch

`make parity` compares the port with the 21 golden fixtures in `tests/fixtures/`, on the CPU
and on the GPU, and prints a table. The limits are 1e-4 for the output and for every
attention and MLP output, 1e-4 for the relative error, and 1e-3 for attention
probabilities. None is relaxed.

Largest absolute differences per modality (2026-12-31, RTX 4050 Laptop):

| Modality | Output, CPU | Output, GPU | Worst layer, CPU | Worst layer, GPU | Attention, either |
|---|--:|--:|--:|--:|--:|
| EEG | 6.6e-06 | 7.9e-06 | 2.6e-05 | 4.7e-05 | 1.4e-06 |
| MEG | 9.5e-06 | 7.2e-06 | 1.9e-05 | 2.9e-05 | 1.2e-06 |
| iEEG | 5.1e-06 | 4.6e-06 | 3.8e-05 | 4.2e-05 | 2.6e-06 |
| fNIRS | 4.3e-06 | 4.3e-06 | 2.2e-05 | 4.0e-05 | 1.7e-06 |
| fMRI | 6.1e-06 | 7.4e-06 | 3.1e-05 | 2.7e-05 | 1.1e-06 |

PyTorch's own CPU and CUDA results differ by similar amounts: up to 1.1e-5 in the output and
7.1e-5 in a layer. `manifest.json` records those differences for each fixture.

### Precision pitfalls

- **The reference uses bfloat16 on CUDA.** Its attention kernel moves the output by about
  0.02. The golden values therefore come from the CPU, where everything is float32. Outputs
  computed with the original code on a GPU will differ from this port by that amount.
- **TensorFlow uses TF32 on recent GPUs by default**, which moves the output by about 0.01.
  Creating an `Encoder` turns TF32 off for the whole process. Pass
  `config_overrides={"allow_tf32": True}` to prevent that. ONNX Runtime has the same default
  (`use_tf32`).
- **Epsilons matter.** An RMSNorm epsilon of 1e-6 instead of 1e-5 moves the output by 2e-3,
  and a group normalization epsilon of 1e-6 by 4e-4. The tanh approximation of GELU moves it
  by 2e-3.

### Fixtures

`scripts/reference/make_fixtures.py` writes them. Two choices keep them at 35 MB:

- Sequences of more than 136 tokens store activations for 48 tokens and attention rows for 12.
  Their final output is complete.
- fMRI inputs are rounded to multiples of 1/8.

There are no float16 fixtures: the checkpoint is float32, and the reference has no float16
mode. The fixtures contain no weights, so the parity tests need the weights file. Where it is
missing, `make test-all` skips them and `make parity` fails.

### Path taken

The manual port reached parity, so the planned fallbacks (onnx2tf, then ONNX Runtime) were
not needed. ONNX exports of the reference exist in `~/refs/onnx/`, with their settings in
`EXPORT.md`. They match PyTorch within 1e-5, but nothing in LoRAscope uses them.

## Data pipeline

`lorascope.data` turns public OpenNeuro recordings into `.npz` files whose arrays `inputs` and
`channel_positions` are the encoder's inputs. There are five conditions: two EEG, one MEG, one
iEEG and one fNIRS. DVC runs the stages in `dvc.yaml` and records the hash of every result.

```text
download → preprocess → split → tensorize → manifest
```

| File | Contents |
|---|---|
| `config.py` | the settings of a condition, checked when they are read |
| `loader.py` | downloads a dataset and lists its recordings |
| `preprocess.py` | filters, sensor positions and windows, for each modality |
| `split.py` | assigns whole people to training, validation or test |
| `tensorize.py` | cuts the windows and writes the tensor files |
| `manifest.py` | describes and validates `data/manifest.json` |

[data.md](data.md) has the conditions, licences, limitations and instructions.

## LoRA adapters

`lorascope.lora` puts a small trainable update next to the attention projections and the patch
projection of a frozen encoder. `inject_lora` returns an adapted copy of an encoder, and
`AdapterRegistry` keeps the trained matrices in `outputs/adapters/`. A new adapter does not
change the encoder's output by a single bit. [lora.md](lora.md) has the details.

## Training

`lorascope.training` trains one adapter per condition. Part of each window is hidden, and the
adapted encoder has to produce the same output as the frozen encoder does for the complete window.
MLflow records every run and keeps the adapters under names with movable aliases, through which
the API and the deployment load them. [training.md](training.md) has the details.

## Probes

`lorascope.probes` measures what an adapter changes inside the encoder: the similarity of each layer
with the frozen encoder, the attention maps, how well labels can be read, the weight changes, and the
effect of switching off single blocks. By default it compares 13 layers: the attention and MLP output
of all 6 blocks, and the final output. It runs during training and as a command.
[probes.md](probes.md) has the details.

## Analysis API

`lorascope.api` is a FastAPI application that finds adapters in the MLflow registry, runs probes on
demand, and returns the metrics and files of runs. It is for analysis and not for inference: a request
names a condition of the corpus, and can never bring its own recordings.

```text
request → schemas → registry (MLflow: name and alias → version)
                  → corpus   (manifest: condition and seed → windows)
                  → caches   (frozen encoder per modality, adapted encoder per version)
                  → probes   (one at a time, in a thread)  → response, files, optional MLflow run
```

Frozen encoders are shared and never modified. Adapted encoders are kept by version, so moving an alias
never leads to old weights. [api.md](api.md) has the details.

## Deployment

`lorascope.serving` and `deploy/` turn this into a stack of five containers: `make docker-up`. The
[overview](#overview) shows how they are connected.

| File | Contents |
|---|---|
| `serving/export.py` | writes an encoder, with or without an adapter, as a versioned SavedModel |
| `serving/promote.py` | serves the adapter that an MLflow alias points to |
| `serving/client.py` | asks TensorFlow Serving for outputs |
| `deploy/` | Compose files, Dockerfiles, and the configuration of every service |

- **The inference plane returns final outputs only,** from a fixed graph. Everything that looks inside the
  network needs the encoder as Python objects, and runs in the API.
- **Adapters are baked in** for serving: the SavedModel computes with the frozen kernel and the
  LoRA matrices, and has no switch for the adapter.
- **Weights are mounted and never part of an image,** because their licence differs from the code's.

[deployment.md](deployment.md) has the details.

## CI

Every pull request is linted, type-checked and tested without a GPU, weights or recordings, and the Docker images are
built but not started. Parity with PyTorch and everything else that needs the real model is only checked locally, or by a
workflow for a self-hosted runner. [ci.md](ci.md) has the details.
