# LoRAscope bootstrap report

Date: 2026-12-31. Branch: `chore/bootstrap`. All paths under `~/refs` are in WSL2 Ubuntu (`/home/user/refs`).

## 1. Machine and GPU

| Item | Value |
|---|---|
| Host OS | Windows 11 Home Single Language, build 26300 |
| Working OS | Ubuntu 24.04.4 LTS in WSL2, kernel 6.6.87.2 |
| Python | 3.12.3 (Ubuntu system Python) |
| Package manager | `uv` 0.14.0, installed in `~/.local/bin` |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6141 MiB VRAM |
| Driver / CUDA | 566.26 / 12.7 |
| `nvcc` | Not installed, not needed (the wheels carry their CUDA libraries) |
| Memory in WSL2 | About 15 GB of the laptop's 31 GB |
| Free disk on C: | 209 GB before, 205 GB after |

The brief says to stop on Windows. Work stopped there after the pre-flight checks and continued in WSL2 once the user approved it.

## 2. Reference repo

- Clone: `~/refs/universal-brain`, default branch `main`
- Pinned commit: `57091e4458ab1a97f2507bd05e66a4dfb182b212` (also in `~/refs/universal-brain.pin`)
- Last commit: 2026-12-26, "Initial commit" (the only commit). Tags: `v0.1.0`, `v0.1.1`
- Dependencies: `pyproject.toml` only, Python 3.12 or later
- Open issue count: not visible in a clone
- **The model code is not in this repo.** The repo holds configs, the processor and thin loaders. The encoder is in `neuraltrain==0.5.0`, preprocessing in `neuralset==0.5.0`, and the LoRA setup in `neuralbench==0.5.0`. All three are pinned exactly in `pyproject.toml`.

Platform assumptions:

- On CUDA GPUs from Ampere onwards, attention uses `torch.nn.attention.varlen` in half precision. Elsewhere it uses SDPA, one sequence at a time.
- `torchtitan` imports `triton`; the repo stubs that one module when `triton` is missing (CPU-only PyTorch, macOS).
- Pretraining (`launch.py`) assumes Slurm. Inference does not.

## 3. Encoder findings

### Size

| Model | Blocks | Width | Heads |
|---|--:|--:|--:|
| XTiny | 6 | 128 | 2 |
| Tiny | 12 | 192 | 3 |
| Small | 12 | 384 | 6 |
| Base | 12 | 768 | 12 |
| Large (not released) | 24 | 1024 | 16 |

### Block structure

TorchTitan Llama 3 blocks (`neuraltrain/models/_titan.py`), non-causal, pre-norm. No linear layer in a block has a bias.

| Part | Name in the state dict (block `N`) |
|---|---|
| Attention | `encoder.layers.N.attention.{wq,wk,wv,wo}.weight` (**`wq`/`wk`/`wv`/`wo` confirmed**) |
| Feed-forward (SwiGLU) | `encoder.layers.N.feed_forward.{w1,w2,w3}.weight` |
| Norms (RMSNorm) | `encoder.layers.N.attention_norm`, `encoder.layers.N.ffn_norm`, final `encoder.norm` |

- In a loaded encoder the same modules sit one level deeper, under `model.encoder.layers.N`.
- XTiny's feed-forward width is 512.
- Rotary embeddings are off (`pos_embed: none`). Positions are added to the tokens before the first block.
- Four learned register tokens (`register_tokens`) are appended to every sequence and dropped from the output.
- Padded tokens are removed before attention, and their outputs are zeros.
- **The transformer has no modality-specific branches.** Everything device-specific is in `tokenizers.<device>`, plus one learned `encoder_modality_embed` per device.

### Input layers

| Device | One token | `input_proj` | Channel or patch position embedding |
|---|---|---|---|
| EEG | 1 channel x 100 samples (0.5 s) | 4 x (Conv1d, GroupNorm, GELU), then Linear | Fourier features of xyz |
| MEG | 1 sensor x 100 samples (0.5 s) | Same as EEG | xyz, plus a linear map of direction and coil type (`sensor_proj`) |
| iEEG | 1 contact x 250 samples (0.5 s) | Same as EEG | xyz, plus region and type embeddings |
| fNIRS | 1 source-detector pair (HbO and HbR) x 10 samples (2 s) | One Linear (20 to width) | xyz, plus region and type embeddings |
| fMRI | 1 of 407 cortical or subcortical patches x 2 samples (2 s) | Low-rank map per patch (rank 64, shared `up`) | Fourier features of the patch centroid |

- The convolution blocks have 128 channels, kernels 9/7/3/3, strides 5/4/2/2, paddings 4/3/1/1 and 8 groups.
- Time embedding: fixed sinusoids of real seconds (`base` 640, fastest 10 Hz), taken at the centre of each token.
- An xyz of all zeros means "position unknown" and gets a learned embedding. All -0.1 means padding, and that channel is masked out.

### Processor

- Entry point: `universal_brain.load_processor(model, device=...)`, then `processor(recording, starts=[...], duration=...)`. It returns the encoder's keyword arguments.
- `x`: float32, `(windows, channels, samples)`
- `channel_positions`: `(windows, channels, features)`, not used for fMRI
- Encoder output: `(windows, channels x time patches, width)`

| Device | Rate | Filters | Scaling | Coordinates |
|---|--:|---|---|---|
| EEG | 200 Hz | Notch 50/60 Hz, band-pass 0.1-75 Hz | Robust, clip at 20 | MNI305, metres |
| MEG | 200 Hz | As EEG | Robust, clip at 20 | MNI305, metres; 8 columns (xyz, direction, coil type) |
| iEEG | 500 Hz | Notch 50/60 Hz, band-pass 0.1-200 Hz | Robust, clip at 20 | Head frame, metres x 4.348 |
| fNIRS | 5 Hz | Band-pass 0.01-0.5 Hz | Robust, clip at 5 | MNI305 midpoint of the pair, metres; 5 s lag |
| fMRI | 1 Hz | Detrended | Z-score per grayordinate | 91k fs_LR CIFTI grayordinates, standard order; 5 s lag |

To match EEG, MEG and iEEG preprocessing exactly, keep this order (`neuralset/extractors/neuro.py`):

1. Notch at 50 and 60 Hz **and their harmonics** below Nyquist (the README mentions only 50 and 60 Hz)
2. Zero-phase FIR band-pass with MNE defaults
3. Resample
4. Fit `RobustScaler` per channel on the **whole recording**, not on each window
5. Store as float16
6. Cut the windows, then clip

## 4. LoRA findings

**No adapters are released, and the `universal-brain` repo contains no LoRA code. Its `neuralbench` dependency does ship a LoRA setup for this model.**

| Setting | Value |
|---|---|
| Target modules | `[wq, wk, wv, wo]`, the same for all five devices |
| `LoraConfig` defaults | `r=8`, `lora_alpha=16`, `lora_dropout=0.0`, `bias="none"` |
| Presets | `lplora-r8_mean_linear`, `lplora-r8_no-agg_attentive`: `r=8`, `lora_alpha=16`, `lora_dropout=0.1` |
| Training schedule | The probe head trains alone first; adapters are released at epoch 3 |

- Targets are set in `neuralbench/models/universal_brain_<device>.yaml`.
- Injection happens in `neuralbench/modules.py`, where `DownstreamWrapper` calls `peft.get_peft_model`.
- The feed-forward layers `w1`, `w2` and `w3` are not targeted.

Checked on XTiny's EEG encoder with `peft` 0.22.0 and `r=8`: those targets matched 24 modules (6 blocks x 4), all in `encoder.layers.N.attention`, for 49,152 trainable parameters.

## 5. Checkpoints

| Model | Hugging Face repo | Encoder params | Total params | File size | Status |
|---|---|--:|--:|--:|---|
| XTiny | `facebook/universal-brain-xtiny` | 1.6M | 46,131,310 | 184.5 MB | Published, downloaded |
| Tiny | `facebook/universal-brain-tiny` | 5.3M | 49,957,568 | 199.9 MB | Published |
| Small | `facebook/universal-brain-small` | 21M | 66,150,336 | 264.6 MB | Published |
| Base | `facebook/universal-brain-base` | 85M | 130,386,368 | 521.6 MB | Published |
| Large | none public | 308M | 354M | n/a | "Coming soon" |

- Encoder counts and Large's total are the README's. The other totals count every tensor in the published files.
- In XTiny, the fMRI input layer alone holds 43.7M of the 46.1M parameters. The encoder blocks hold 1.57M.
- Published files hold the encoder and input layers only, with no decoder.
- Downloaded: `~/refs/weights/universal-brain-xtiny`, revision `70e666113005cfc2af033b4c4fab898e396c9216`. The `v0.1` tag has identical weights; only its README differs.
- The authors trained these v0.1 checkpoints on a subset of the studies and say updated ones are coming, so always load by revision.

## 6. Licensing

**Code: MIT.** From `LICENSE`:

> MIT License
>
> Copyright (c) Meta Platforms, Inc. and affiliates.

**Weights: CC BY-NC 4.0, non-commercial use only.** From the README:

> Weights: CC BY-NC 4.0 (non-commercial use).

The Hugging Face model card agrees: `license: cc-by-nc-4.0`.

## 7. Environments

| | `ref-torch` | `dev-tf` |
|---|---|---|
| Path | `~/refs/envs/ref-torch` | `~/refs/envs/dev-tf` |
| Activate | `source ~/refs/envs/ref-torch/bin/activate` | `source ~/refs/envs/dev-tf/bin/activate` |
| Python | 3.12.3 | 3.12.3 |
| Framework | PyTorch 2.14.1+cu126 | TensorFlow 2.22.1 |
| GPU check | `cuda.is_available()` is True, RTX 4050 Laptop GPU | `GPU:0` listed; matmul and conv ran on it |
| Other key versions | neuraltrain, neuralset and neuralbench 0.5.0; torchtitan 0.2.2; peft 0.22.0 | onnx 1.24.0, onnxruntime-gpu 1.26.0, tf2onnx 1.18.0, numpy 2.5.5 |
| Freeze file | `~/refs/ref-torch.freeze.txt` | `~/refs/dev-tf.freeze.txt` |

Neither environment contains the other's framework. Activation commands and notes are in `~/refs/envs.meta.txt`.

`dev-tf` needs two pins, because the newest versions break it:

- **`numpy<2.6`**: TensorFlow 2.22.1 crashes on import with NumPy 2.6.0.
- **`onnxruntime-gpu<1.27`**: later releases need CUDA 13. This driver supports 12.7, so they fall back to CPU.

The reference repo is installed in editable mode with its build metadata redirected to `~/refs/envs/.egg-info`, so the clone stays unmodified.

## 8. Smoke test

**Passed on CUDA**, using the released XTiny weights with the EEG input layer.

| Item | Value |
|---|---|
| Input `x` | `(2, 8, 1600)` float32: 2 windows, 8 channels, 8 s at 200 Hz |
| Input `channel_positions` | `(2, 8, 3)` float32, metres |
| Output | `(2, 128, 128)` float32: 8 channels x 16 time patches, width 128 |
| Output device | `cuda:0` |
| Seed | 20261231 |
| Repeat run on CUDA | Identical |
| Peak VRAM | 21 MiB |
| Fixture | `~/refs/smoke/golden_smoke.npz` |

The fixture holds the inputs, the seed and two outputs:

- `output`: the CUDA run, where attention ran in **bfloat16**
- `output_cpu_fp32`: the same input on CPU in float32

The two differ by at most 0.019 (mean 0.0019) against an output standard deviation of 1.19.

The input is random noise, so this checks the numerics, not decoding quality. The MEG, iEEG, fNIRS and fMRI input layers were inspected but not run.

## 9. Blocking issues

None.

## 10. Recommended changes to the next phase

**Plan**

1. **Decide where the LoRA adapters come from.** None are released, so LoRAscope has to train its own or get them elsewhere.
2. **Pin the `neuro*` packages as well as the repo commit.** The model code is in `neuraltrain`, so the commit alone does not fix it.
3. **Keep the weights' non-commercial licence in view** before publishing anything built on them.

**Matching PyTorch in TensorFlow**

4. **Compare against `output_cpu_fp32`, not `output`.** The CUDA run includes bfloat16 rounding that TensorFlow should not reproduce.
5. **Turn off TF32 for comparisons.** This reduced-precision mode is on by default in TensorFlow and ONNX Runtime. On a 64 x 64 matmul it raised the maximum error from 5.9e-6 to 1.1e-2.
   - TensorFlow: `tf.config.experimental.enable_tensor_float_32_execution(False)`
   - ONNX Runtime: CUDA provider option `use_tf32=0`
   - PyTorch keeps it on for CUDA convolutions (`torch.backends.cudnn.allow_tf32`)
6. **Watch these layer differences when porting:**
   - The strided convolutions use fixed symmetric padding, which TensorFlow's `SAME` does not reproduce.
   - PyTorch's GroupNorm epsilon is 1e-5, while Keras defaults to 1e-3.
   - RMSNorm's epsilon is 1e-5.

**ONNX**

7. **Write GELU as `0.5 * x * (1 + erf(x / sqrt(2)))`.** `tf.nn.gelu` exports an `Erfc` operation that ONNX does not have, and the converted model fails to load. The `erf` form converted and matched TensorFlow on the GPU to 9.5e-7.
8. **Port the weights by name instead of exporting the PyTorch encoder to ONNX.** Its attention uses `varlen_attn` on CUDA and splits sequences by data-dependent lengths on CPU, and both are likely to break an export. This was not tested.

**Machine**

9. **Turn on TensorFlow memory growth** (`TF_FORCE_GPU_ALLOW_GROWTH=true`). By default TensorFlow reserves nearly all of the 6 GB, which Windows also uses.
10. **Start with XTiny and measure VRAM before moving up.** Small and Base were not tested on this GPU.

## Choices made where the brief was ambiguous

- Used WSL2 Ubuntu instead of stopping for good on Windows, with the user's approval.
- Installed `uv`, because Ubuntu had neither `pip` nor a working `venv`.
- Used PyTorch's `cu126` build, the newest one that does not exceed the driver's CUDA 12.7.
- Downloaded XTiny from `main` at a fixed revision. The weights are identical to the `v0.1` tag.
- Ran the smoke test on released weights rather than random ones, so the fixture stays useful for parity tests.
- Added the CPU float32 output to the fixture, which the brief did not ask for.
