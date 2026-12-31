"""Generate the golden fixtures in ``tests/fixtures/`` from the PyTorch reference.

Run in the ``ref-torch`` environment, after ``dump_weights.py``:

    python scripts/reference/make_fixtures.py

Outputs come from the reference on the CPU, where everything runs in float32. On CUDA the
reference runs attention in bfloat16, which is too coarse to test a port against.

Each ``.npz`` holds the inputs (``input/<name>``), the encoder output (``output``), layer
activations (``layer/<name>``) and attention probabilities (``attention/block_<i>``).
Block activations and attention maps include the register tokens, which come last.
For long sequences, only the tokens in ``token_rows`` (activations) and the query tokens
in ``attention_rows`` (attention maps) are kept, to limit the file size.
"""

import concurrent.futures
import json
import multiprocessing
import sys

import common
import numpy as np

SEED = 20261231
INVALID = -0.1  # marks padded channels and missing channel features
FULL_TOKENS = 140  # longer sequences keep a subset of their tokens
MAX_TOTAL_MB = 50

# name -> (modality, batch size, channels, samples, variant)
CASES = {
    "eeg_b4_short": ("eeg", 4, 8, 200, "plain"),
    "eeg_b2_medium": ("eeg", 2, 8, 800, "plain"),
    "eeg_b1_long": ("eeg", 1, 8, 1600, "plain"),
    "eeg_b2_smoke": ("eeg", 2, 8, 1600, "smoke"),
    "eeg_b3_padded": ("eeg", 3, 8, 750, "padded"),
    "meg_b4_short": ("meg", 4, 8, 200, "plain"),
    "meg_b2_medium": ("meg", 2, 8, 800, "plain"),
    "meg_b1_long": ("meg", 1, 8, 1600, "plain"),
    "meg_b2_padded": ("meg", 2, 8, 400, "padded"),
    "ieeg_b4_short": ("ieeg", 4, 8, 500, "plain"),
    "ieeg_b2_medium": ("ieeg", 2, 8, 2000, "separate"),
    "ieeg_b1_long": ("ieeg", 1, 8, 4000, "plain"),
    "ieeg_b2_padded": ("ieeg", 2, 8, 1000, "padded"),
    "fnirs_b4_short": ("fnirs", 4, 16, 10, "plain"),
    "fnirs_b2_medium": ("fnirs", 2, 16, 40, "plain"),
    "fnirs_b1_long": ("fnirs", 1, 16, 80, "plain"),
    "fnirs_b2_padded": ("fnirs", 2, 16, 20, "padded"),
    "fmri_b4_short": ("fmri", 4, 91282, 2, "plain"),
    "fmri_b2_medium": ("fmri", 2, 91282, 5, "padded"),
    "fmri_b1_long": ("fmri", 1, 91282, 16, "plain"),
    "fmri_b2_cortex": ("fmri", 2, 59412, 6, "cortex"),
}


def channel_features(rng: np.random.Generator, batch: int, channels: int, radius: float):
    """``[x, y, z, region, region, type]`` rows that cover every kind of missing value."""
    features = np.empty((batch, channels, 6), np.float32)
    features[..., :3] = rng.uniform(-radius, radius, (batch, channels, 3))
    features[..., 3:5] = rng.integers(1, 105, (batch, channels, 2))
    features[..., 5] = rng.integers(0, 10, (batch, channels))
    features[:, 1, :3] = 0  # unknown position, known regions
    features[:, 2, 3:5] = INVALID  # known position, unknown regions
    features[:, 3, 4] = INVALID  # one region only
    features[:, 4, 5] = INVALID  # unknown type
    features[:, 5] = (0, 0, 0, INVALID, INVALID, 2)  # only the type is known
    features[:, 6] = (0, 0, 0, 0, INVALID, 1)  # "Unknown" region, which has no centroid
    return features


def make_inputs(name: str) -> dict[str, np.ndarray]:
    """The seeded inputs of one fixture."""
    modality, batch, channels, samples, variant = CASES[name]
    if variant == "smoke":
        with np.load(common.REFS / "smoke" / "golden_smoke.npz") as smoke:
            return {key: smoke[key] for key in ("x", "channel_positions")}

    rng = np.random.default_rng([SEED, list(CASES).index(name)])
    x = rng.standard_normal((batch, channels, samples), np.float32)
    if modality == "fmri":
        # Multiples of 1/8 compress about four times better, which keeps the file small.
        x = np.round(x * 8) / 8
        if variant == "padded":
            x[1, 59412:] = 0  # a recording without subcortex
        if variant != "cortex":
            return {"x": x}
        # Cortex only, at a sampling interval of 1.5 s. The second recording is shorter.
        times = np.zeros((batch, samples, 2), np.float32)
        times[..., 0] = 1.5 * np.arange(samples)
        times[..., 1] = 1
        x[1, :, 3:] = 0
        times[1, 3:] = 0
        return {"x": x, "sample_times": times}

    inputs = {"x": x}
    if modality == "eeg":
        positions = rng.uniform(-0.08, 0.08, (batch, channels, 3)).astype(np.float32)
    elif modality == "meg":
        positions = np.zeros((batch, channels, 8), np.float32)
        positions[..., :3] = rng.uniform(-0.12, 0.12, (batch, channels, 3))
        direction = rng.standard_normal((batch, channels, 3))
        positions[..., 3:6] = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
        coil = rng.integers(0, 2, (batch, channels))
        positions[..., 6:] = np.eye(2)[coil]
    elif modality == "ieeg":
        positions = channel_features(rng, batch, channels, radius=0.3)
    else:  # both channels of an fNIRS pair share their features
        positions = channel_features(rng, batch, channels // 2, radius=0.08)
        positions = np.repeat(positions, 2, axis=1)

    if variant == "padded":
        positions[:, 0, :3] = 0  # position known to be unknown
        if modality == "fnirs":
            positions[:, 1, :3] = 0
        padding = slice(-2, None)
        x[-1, padding] = 0
        positions[-1, padding] = INVALID
        if modality == "eeg":
            x[1] = 0  # a window without any signal
    if variant == "separate":  # as separate inputs, where -1 marks a missing code
        regions, types = positions[..., 3:5].copy(), positions[..., 5:].copy()
        regions[regions == np.float32(INVALID)] = -1
        types[types == np.float32(INVALID)] = -1
        inputs |= {"channel_regions": regions, "channel_types": types}
        positions = positions[..., :3]
    return inputs | {"channel_positions": positions}


def run(encoder, inputs: dict[str, np.ndarray], device: str = "cpu"):
    """The output, layer activations and attention probabilities of one forward pass."""
    import torch

    model = encoder.model
    transformer = model.encoder
    tokenizer = model.tokenizers[encoder.modality]
    packed: dict[str, torch.Tensor] = {}
    dense: dict[str, torch.Tensor] = {}
    hooks = []

    def keep(name):
        return lambda _module, _args, out: packed.__setitem__(name, out[0].detach())

    def keep_attention_input(name):
        return lambda _module, args: packed.__setitem__(name, args[0][0].detach())

    def keep_projection(_module, _args, out):  # (batch, dim, space, time)
        dense["input_projection"] = out.detach().movedim(1, -1).flatten(1, 2)

    def keep_sequence(_module, args, kwargs):
        dense["sequence"] = args[0].detach()
        dense["valid"] = kwargs["mask"].detach()

    hooks.append(tokenizer.input_proj.register_forward_hook(keep_projection))
    hooks.append(transformer.register_forward_pre_hook(keep_sequence, with_kwargs=True))
    for index, block in transformer.layers.items():
        hooks.append(block.attention.register_forward_hook(keep(f"block_{index}/attention")))
        hooks.append(block.feed_forward.register_forward_hook(keep(f"block_{index}/mlp")))
        hooks.append(block.attention.register_forward_pre_hook(keep_attention_input(index)))
    try:
        with torch.no_grad():
            arguments = {k: torch.from_numpy(v).to(device) for k, v in inputs.items()}
            output = encoder(**arguments)
    finally:
        for hook in hooks:
            hook.remove()

    valid = dense["valid"]
    batch, length = valid.shape
    index = valid.flatten().nonzero().squeeze(1)

    def unpack(tensor):  # (valid tokens, dim) -> (batch, length, dim), zeros elsewhere
        full = tensor.new_zeros(batch * length, tensor.shape[-1])
        return full.index_copy(0, index, tensor).view(batch, length, -1)

    layers = {
        "input_projection": dense["input_projection"],
        "embeddings": dense["sequence"][:, : -model.config.n_register_tokens]
        * valid[:, : -model.config.n_register_tokens, None],
    }
    attention = {}
    for i, block in transformer.layers.items():
        for part in ("attention", "mlp"):
            layers[f"block_{i}/{part}"] = unpack(packed[f"block_{i}/{part}"])
        # The reference never returns its attention probabilities. Recompute them from its
        # own query and key layers, and check that they give the module's actual output.
        module = block.attention
        tokens = unpack(packed[i])
        with torch.no_grad():
            q, k, v = (
                layer(tokens).unflatten(-1, (-1, module.head_dim)).transpose(1, 2)
                for layer in (module.wq, module.wk, module.wv)
            )
            scores = q @ k.transpose(-1, -2) / module.head_dim**0.5
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
            probabilities = scores.softmax(-1) * valid[:, None, :, None]
            rebuilt = module.wo((probabilities @ v).transpose(1, 2).flatten(2))
        error = (rebuilt - layers[f"block_{i}/attention"]).abs().max().item()
        assert error < 2e-5, f"block {i}: recomputed attention is off by {error}"
        attention[f"block_{i}"] = probabilities

    def to_numpy(tensors):
        return {name: tensor.cpu().numpy() for name, tensor in tensors.items()}

    return output.cpu().numpy(), to_numpy(layers), to_numpy(attention)


def evenly_spaced(count: int, length: int) -> np.ndarray:
    """``count`` token indices over the sequence, always with the last 4 (registers)."""
    spread = np.linspace(0, length - 5, count - 4).round().astype(np.int64)
    return np.concatenate([spread, np.arange(length - 4, length)])


def make_modality(modality: str) -> list[dict]:
    """Write every fixture of one modality, and return their manifest entries."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder = common.load_reference(modality)
    encoder.max_batch_size = None
    common.use_float32_attention(encoder)  # only matters for the CUDA comparison below

    entries = []
    for name, (case_modality, _, _, _, variant) in CASES.items():
        if case_modality != modality:
            continue
        inputs = make_inputs(name)
        output, layers, attention = run(encoder, inputs)
        again, layers_again, attention_again = run(encoder, inputs)
        repeat_diff = max(
            np.abs(a - b).max()
            for a, b in [
                (output, again),
                *((layers[k], layers_again[k]) for k in layers),
                *((attention[k], attention_again[k]) for k in attention),
            ]
        )
        assert repeat_diff <= 1e-6, f"{name}: runs differ by {repeat_diff}"

        cuda_diff = None
        if torch.cuda.is_available():
            on_cuda, cuda_layers, _ = run(encoder.to("cuda"), inputs, "cuda")
            encoder.to("cpu")
            cuda_diff = {
                "output": float(np.abs(on_cuda - output).max()),
                "worst_layer": max(float(np.abs(cuda_layers[k] - layers[k]).max()) for k in layers),
            }

        arrays = {f"input/{key}": value for key, value in inputs.items()} | {"output": output}
        length = attention["block_0"].shape[-1]
        sampled = length > FULL_TOKENS
        if sampled:
            token_rows, attention_rows = evenly_spaced(48, length), evenly_spaced(12, length)
            arrays |= {"token_rows": token_rows, "attention_rows": attention_rows}
            data_rows = token_rows[:-4]
            layers = {
                key: value[:, token_rows if key.startswith("block") else data_rows]
                for key, value in layers.items()
            }
            attention = {key: value[:, :, attention_rows] for key, value in attention.items()}
        arrays |= {f"layer/{key}": value for key, value in layers.items()}
        arrays |= {f"attention/{key}": value for key, value in attention.items()}
        assert all(np.isfinite(value).all() for value in arrays.values())
        path = common.FIXTURES / f"{name}.npz"
        np.savez_compressed(path, **arrays)

        entries.append(
            {
                "file": path.name,
                "modality": modality,
                "variant": variant,
                "batch_size": inputs["x"].shape[0],
                "channels": inputs["x"].shape[1],
                "sequence_length": inputs["x"].shape[2],
                "tokens": length - 4,
                "all_tokens_stored": not sampled,
                "dtype": "float32",
                "seed": SEED,
                "size_bytes": path.stat().st_size,
                "repeat_max_abs_diff": float(repeat_diff),
                "torch_cuda_float32_max_abs_diff": cuda_diff,
            }
        )
        print(f"{name}: {length - 4} tokens, {path.stat().st_size / 1e6:.2f} MB", cuda_diff)
    return entries


def main() -> None:
    import torch

    modalities = sys.argv[1:] or list(common.MODALITIES)
    common.FIXTURES.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(2, mp_context=context) as pool:
        entries = [entry for part in pool.map(make_modality, modalities) for entry in part]
    if set(modalities) != set(common.MODALITIES):
        print("partial run: manifest not written")
        return

    total = sum(entry["size_bytes"] for entry in entries)
    assert total < MAX_TOTAL_MB * 1e6, f"{total / 1e6:.1f} MB of fixtures"
    onnx_manifest = common.ONNX_DIR / "manifest.json"
    manifest = {
        "model_name": common.MODEL_NAME,
        "model_revision": common.model_revision(),
        "universal_brain_commit": common.reference_commit(),
        "torch_version": torch.__version__,
        "generated_on": "cpu, float32",
        "notes": [
            "float16 is skipped: the checkpoint is float32, and the reference only uses half "
            "precision (bfloat16) inside its CUDA attention kernel.",
            "Sequences of more than 136 tokens store activations and attention maps for a "
            "subset of tokens. Their final output is complete.",
            "fMRI inputs are rounded to multiples of 1/8 so that they compress well.",
        ],
        "onnx": json.loads(onnx_manifest.read_text()) if onnx_manifest.exists() else None,
        "fixtures": entries,
    }
    path = common.FIXTURES / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(entries)} fixtures, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
