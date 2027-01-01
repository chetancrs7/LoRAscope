# LoRA adapters

LoRA (low-rank adaptation) freezes a trained network and learns a small change next to some of
its linear layers. For a layer with kernel `W`, the adapted layer computes

```text
y = x @ W + b  +  (x @ A) @ B * scaling
```

`A` has the shape `(in_features, rank)` and `B` has `(rank, out_features)`. Only they are
trained. LoRAscope uses LoRA for two reasons:

- The recordings come from five people per condition, which is too little to retrain the whole
  encoder.
- The change of each layer is one explicit matrix, `A @ B * scaling`. Later phases can measure
  it, decompose it and compare it between conditions.

`lorascope.lora` is written from scratch. It uses neither PEFT nor loralib.

| File | Contents |
|---|---|
| `config.py` | `LoRAConfig`: rank, alpha, dropout, targets and initialisation |
| `layer.py` | `LoRALinear`: a frozen `Dense` layer with `A` and `B` |
| `inject.py` | `inject_lora`, `list_targets`, `count_trainable_params` |
| `adapter.py` | `LoRAAdapter`, `AdapterRegistry`, `apply_adapter` |

## Usage

```python
from pathlib import Path

from lorascope.encoder import Encoder
from lorascope.lora import (
    AdapterRegistry,
    LoRAAdapter,
    apply_adapter,
    count_trainable_params,
    inject_lora,
    load_lora_config,
)

weights = Path.home() / "refs/weights/universal-brain-xtiny-npz/encoder.npz"
encoder = Encoder(weights, "eeg")

# Inject. The result is a new encoder: the original is not modified.
config = load_lora_config("configs/lora/eeg_oddball.yaml")
adapted = inject_lora(encoder, config)
print(count_trainable_params(adapted))
trainable = adapted.model.trainable_variables  # the A and B matrices, and nothing else

# Save.
registry = AdapterRegistry("outputs/adapters")
adapter = LoRAAdapter.from_encoder("example", adapted, notes="not trained yet")
registry.add(adapter, overwrite=True)

# Reload into a plain encoder.
restored = apply_adapter(encoder, registry.get("example"))
```

`share_frozen_weights(adapted, encoder)` makes an adapted copy use the original's frozen weights, which
saves memory if many adapters are loaded at once. The analysis API does that.

`apply_adapter` also accepts an encoder that already has fitting LoRA layers. It then replaces
their `A` and `B` in place, which is faster than building new layers.

For training, take the variables from `trainable_variables`. `tape.watched_variables()` also
lists the frozen weights, because TensorFlow does not know what Keras has frozen.

## Scaling

| Setting | `scaling` | With rank 8 and alpha 16 |
|---|---|--:|
| default | `alpha / rank` | 2 |
| `use_rslora: true` | `alpha / sqrt(rank)` | 5.66 |

`A` and `B` mean nothing without this number, so every adapter stores the settings that give it,
and weights with another scaling are rejected.

`LoRALinear.lora_delta()` returns `A @ B * scaling`. On recent GPUs, TensorFlow multiplies
matrices in the imprecise TF32 format unless told otherwise. Creating an `Encoder` turns that
off for the whole process. A program that uses `LoRALinear` without an `Encoder` has to do it
itself, or the changes are only accurate to about three digits. `LoRAAdapter.deltas()` uses
NumPy with float64 and is not affected.

## Why B starts at zero

With `B = 0` the added path is exactly zero, so the adapted encoder starts as the pretrained
one. Training then begins from a known state, and every later difference in the output, the
activations or the attention maps was learned from the data. If both matrices started with
random values, the encoder would be disturbed before the first step, and the analysis could not
separate that noise from what was learned. Both cannot start at zero either: the gradient of
each matrix is a product with the other one, so neither would ever change. `A` therefore starts
with random values, and `B` moves first.

This holds exactly, not only within a tolerance: the tests compare every bit of the output, on
the CPU and the GPU.

`init_a` has these options, which follow the common LoRA implementations:

| `init_a` | Distribution |
|---|---|
| `kaiming_uniform` (default) | uniform within ±1/√in_features |
| `normal` | normal with standard deviation 1/rank |
| `xavier_uniform` | uniform within ±√(6 / (in_features + rank)) |

## Dropout

Dropout acts on the input of the LoRA path, never on the frozen path, and only in training.
**The methods of `Encoder` always run in inference mode, so they never apply it.** Training
([training.md](training.md)) calls the Keras model with `encoder.model(inputs, training=True)`.

## Targets

`Encoder.lora_targets()` lists the layers that can be adapted:

| Path | Shape (in, out) | Count |
|---|---|--:|
| `block_<0–5>/attention/wq`, `wk`, `wv`, `wo` | (128, 128) | 24 |
| `input/patch_projection` | EEG and MEG (256, 128), iEEG (512, 128), fNIRS (20, 128), fMRI (64, 128) | 1 |

An entry of `target_modules` is either the last part of a path, such as `wq`, which selects
that layer in every block, or a whole path, such as `block_0/attention/wq`. An entry that
matches nothing is an error.

- **Attention projections** decide which tokens attend to each other and what they pass on.
  They have the same shape for every modality, so their changes can be compared between
  conditions.
- **The patch projection** is the last linear layer before the tokens. It is specific to the
  modality and can adjust to the recording device. For EEG, MEG and iEEG, convolutions come
  before it. They stay frozen, and because this layer is a `Dense` layer, no convolutional LoRA
  layer is needed.
- **The feed-forward layers are not targets.** The reference does not adapt them either.

**Comparison with the reference:** the `universal-brain` repository has no LoRA code and no
adapters. Its dependency `neuralbench` 0.5.0 adapts `[wq, wk, wv, wo]` with rank 8 and alpha 16,
for all five modalities. The attention targets here are the same 24 layers with the same 49,152
parameters. The patch projection is an addition of LoRAscope.

### Files in `configs/lora`

| File | Targets | Dropout |
|---|---|--:|
| `default.yaml` | attention | 0 |
| `<condition>.yaml`, one per file in `configs/data` | attention and patch projection | 0.1 |

All use rank 8 and alpha 16.

### Number of parameters

| Modality | Frozen | Attention only | With patch projection |
|---|--:|--:|--:|
| EEG | 1,823,958 | 49,152 (2.7%) | 52,224 (2.9%) |
| MEG | 1,824,598 | 49,152 (2.7%) | 52,224 (2.9%) |
| iEEG | 1,871,702 | 49,152 (2.6%) | 54,272 (2.9%) |
| fNIRS | 1,593,046 | 49,152 (3.1%) | 50,336 (3.2%) |
| fMRI | 45,318,166 | 49,152 (0.11%) | 50,688 (0.11%) |

Rank 8 adds 0.11% to the published encoder of 46,131,310 parameters. Most of those belong to the
fMRI input layer, though. For every other modality, the share of the encoder in use is about 3%.
A share below 1% there would need rank 2.

## How layers are wrapped

The encoder's Keras model calls its layers by attribute, for example `attention.wq`.
`inject_lora` copies the encoder, freezes all weights of the copy, and replaces these attributes
by `LoRALinear` layers that hold the original ones. The rest of the model does not change, so
activations and attention maps work as before.

- After injection, `lora_targets()` lists only the wrapped layers.
- Injecting into an encoder that already has LoRA layers is an error.
- An encoder with LoRA layers cannot be copied. Save its adapter and apply it to a plain encoder.

## Adapter files

```text
outputs/adapters/<name>/
├── adapter.json
└── weights.npz
```

`weights.npz` is compressed and holds two float32 arrays per layer, `<module path>/A` and
`<module path>/B`. `adapter.json` holds the rest:

| Key | Contents |
|---|---|
| `name`, `notes`, `created_at` | description |
| `config` | the `LoRAConfig` |
| `modality`, `encoder_name`, `encoder_revision` | the encoder it fits; `apply_adapter` checks them |
| `encoder_sha` | SHA-256 of the released weights, from `~/refs/weights.meta.txt` |
| `encoder_repo_sha` | commit of the reference code, from `~/refs/universal-brain.pin` |
| `training_metadata` | condition, seed, steps, losses, `config_hash` and MLflow run |
| `modules` | the shapes of all arrays; `load` checks them |

A default adapter takes about 200 KB. Adapters contain no encoder weights, but they stay out of
Git: `outputs/` is ignored.

`AdapterRegistry.compare(a, b)` compares the changes `A @ B * scaling` of two adapters, not `A`
and `B`, because many pairs of matrices give the same change. For each layer and overall it
returns both norms, the norm of the difference and the cosine similarity. Layers whose shapes
differ, such as the patch projections of two modalities, are listed separately.
