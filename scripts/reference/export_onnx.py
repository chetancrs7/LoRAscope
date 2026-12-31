"""Export the PyTorch reference encoder to ONNX, one file per modality.

Run in the ``ref-torch`` environment, after ``make_fixtures.py``:

    python scripts/reference/export_onnx.py

The files go to ``~/refs/onnx``, outside the Git repository, with their settings in
``EXPORT.md`` and ``manifest.json``. LoRAscope does not use them: they are a fallback in
case the TensorFlow port cannot match the reference.
"""

import json
import sys
import types

import common
import make_fixtures
import numpy as np

OPSET = 17
TOLERANCE = 1e-4
# The fixture that gives each modality's input names and (fixed) shapes.
EXAMPLES = {
    "eeg": "eeg_b2_medium",
    "meg": "meg_b2_medium",
    "ieeg": "ieeg_b1_long",
    "fnirs": "fnirs_b2_medium",
    "fmri": "fmri_b4_short",
}


def masked_forward(self, x, mask=None):
    """The reference transformer's forward pass, on padded instead of packed sequences.

    The original removes invalid tokens and splits the rest by their number in each
    window. An export would freeze those numbers, so this version masks the tokens.
    """
    import torch.nn.functional as F

    def norm(layer, values):  # opset 17 has no RMSNorm operator
        scale = (values.square().mean(-1, keepdim=True) + layer.eps).rsqrt()
        return values * scale * layer.weight

    keys = mask[:, None, None, :]
    x = x * mask[..., None]
    for block in self.layers.values():
        attention = block.attention
        hidden = norm(block.attention_norm, x)
        q, k, v = (
            layer(hidden).unflatten(-1, (-1, attention.head_dim)).transpose(1, 2)
            for layer in (attention.wq, attention.wk, attention.wv)
        )
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=keys)
        x = x + attention.wo(attended.transpose(1, 2).flatten(2)) * mask[..., None]
        x = x + block.feed_forward(norm(block.ffn_norm, x))
    return norm(self.norm, x) * mask[..., None]


def interpolate_positions(self, features):
    """The reference's placement of iEEG channels by region, without in-place writes.

    The original assigns to a boolean selection, which does not export correctly.
    """
    import torch

    positions, regions = features[..., :3], features[..., 3:5]
    centroids = self.region_centroids
    ids = regions.long().clamp(min=0)
    located = ~centroids.isnan().any(-1)
    weight = ((regions != make_fixtures.INVALID) & located[ids]).float()
    count = weight.sum(-1, keepdim=True)
    mean = (centroids.nan_to_num()[ids] * weight[..., None]).sum(-2) / count.clamp(min=1)
    missing = torch.full_like(mean, make_fixtures.INVALID)
    known = (positions != make_fixtures.INVALID).any(-1) & (positions != 0).any(-1)
    placed = torch.where(count > 0, mean, missing)
    return torch.cat([torch.where(known[..., None], positions, placed), features[..., 3:]], -1)


def register_axis_fixes() -> None:
    """Make the exporter write non-negative axes, the only ones ONNX's Transpose allows.

    torch's own versions of these two operators copy negative axes into the graph.
    """
    from torch.onnx import register_custom_op_symbolic, symbolic_helper

    def transpose(g, tensor, axes):
        return g.op("Transpose", tensor, perm_i=[axis % len(axes) for axis in axes])

    @symbolic_helper.parse_args("v", "is")
    def permute(g, tensor, axes):
        return transpose(g, tensor, axes)

    def constant_axes(value) -> list[int]:  # one axis or a list of them
        if value.node().kind() == "prim::ListConstruct":
            return symbolic_helper._parse_arg(value, "is")
        return symbolic_helper._parse_arg(value, "t").reshape(-1).tolist()

    def movedim(g, tensor, source, destination):
        rank = symbolic_helper._get_tensor_rank(tensor)
        source, destination = constant_axes(source), constant_axes(destination)
        moved = {to % rank: axis % rank for axis, to in zip(source, destination, strict=True)}
        others = iter(axis for axis in range(rank) if axis not in moved.values())
        return transpose(g, tensor, [moved[i] if i in moved else next(others) for i in range(rank)])

    register_custom_op_symbolic("::permute", permute, OPSET)
    register_custom_op_symbolic("::movedim", movedim, OPSET)


def session(path, provider):
    import onnxruntime

    onnxruntime.preload_dlls()
    # TF32 is on by default and reduces float32 matrix products to 10-bit mantissas.
    options = {"use_tf32": "0"} if provider == "CUDAExecutionProvider" else {}
    created = onnxruntime.InferenceSession(path, providers=[(provider, options)])
    assert created.get_providers()[0] == provider, f"{provider} is not available"
    return created


def export(modality: str) -> dict:
    import torch

    encoder = common.load_reference(modality)
    inputs = make_fixtures.make_inputs(EXAMPLES[modality])
    # A second input with other values and other missing channels, to show that the
    # exported graph did not freeze anything about the first.
    other = {name: value.copy() for name, value in inputs.items()}
    other["x"] = np.random.default_rng(1).standard_normal(inputs["x"].shape, np.float32)
    if modality == "fmri":
        other["x"][1, 59412:] = 0
    else:
        other["channel_positions"] = other["channel_positions"][:, ::-1].copy()
        other["channel_positions"][-1, :2] = make_fixtures.INVALID

    def torch_run(values):
        with torch.no_grad():
            return encoder(**{k: torch.from_numpy(v) for k, v in values.items()}).numpy()

    expected = [torch_run(inputs), torch_run(other)]
    transformer = encoder.model.encoder
    transformer.forward = types.MethodType(masked_forward, transformer)
    space_embedding = encoder.model.tokenizers[modality].encoder_pos_embeds["space"]
    if getattr(space_embedding, "region_centroids", None) is not None:
        space_embedding._interpolate = types.MethodType(interpolate_positions, space_embedding)
    rewrite = max(
        float(np.abs(torch_run(values) - wanted).max())
        for values, wanted in zip((inputs, other), expected, strict=True)
    )
    assert rewrite < 2e-5, f"{modality}: the masked version is off by {rewrite}"

    common.ONNX_DIR.mkdir(parents=True, exist_ok=True)
    path = common.ONNX_DIR / f"universal-brain-xtiny-{modality}.onnx"
    names = list(inputs)

    class Positional(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder

        def forward(self, *args):
            return self.encoder(**dict(zip(names, args, strict=True)))

    register_axis_fixes()
    torch.onnx.export(
        Positional().eval(),
        tuple(torch.from_numpy(value) for value in inputs.values()),
        str(path),
        input_names=names,
        output_names=["tokens"],
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model)
    assert next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")) == OPSET
    result = {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "opset": OPSET,
        "example_fixture": EXAMPLES[modality],
        "input_shapes": {name: list(value.shape) for name, value in inputs.items()},
        "masked_rewrite_max_abs_diff": rewrite,
        "max_abs_diff": {},
    }
    for provider in ("CPUExecutionProvider", "CUDAExecutionProvider"):
        runner = session(str(path), provider)
        diffs = [
            float(np.abs(runner.run(None, values)[0] - wanted).max())
            for values, wanted in zip((inputs, other), expected, strict=True)
        ]
        assert max(diffs) < TOLERANCE, f"{modality} on {provider}: {diffs}"
        result["max_abs_diff"][provider] = {"fixture": diffs[0], "other_input": diffs[1]}
    return result


def write_notes(results: dict[str, dict]) -> None:
    import onnx
    import onnxruntime
    import torch

    rows = [
        f"| {modality} | `{r['file']}` | {r['size_bytes'] / 1e6:.1f} MB | `{r['input_shapes']}` | "
        f"{max(r['max_abs_diff']['CPUExecutionProvider'].values()):.1e} | "
        f"{max(r['max_abs_diff']['CUDAExecutionProvider'].values()):.1e} |"
        for modality, r in results.items()
    ]
    versions = ", ".join(f"{m.__name__} {m.__version__}" for m in (torch, onnx, onnxruntime))
    text = f"""# ONNX exports of the Universal Brain XTiny encoder

Written by `scripts/reference/export_onnx.py` in the LoRAscope repository.

- Model: `{common.MODEL_NAME}` at revision `{common.model_revision()}`
- Reference commit: `{common.reference_commit()}`
- Command: `python scripts/reference/export_onnx.py` in the `ref-torch` environment
- Exporter: `torch.onnx.export(..., opset_version={OPSET}, do_constant_folding=True, dynamo=False)`
- Versions: {versions}

| Modality | File | Size | Input shapes | Max diff, CPU | Max diff, CUDA |
|---|---|--:|---|--:|--:|
{chr(10).join(rows)}

Differences are against PyTorch on the CPU in float32, for two inputs per file. The limit is
{TOLERANCE:g}.

## Limits

- **Input shapes are fixed** to the ones above, because the reference turns them into Python
  integers. Change `EXAMPLES` in the script to export other shapes.
- **Any pattern of padded channels works.** The reference packs valid tokens by their number,
  which an export would freeze, so the script replaces that step in memory with masked
  attention and checks that both give the same output.
- **Turn off TF32 on CUDA** (`use_tf32=0`), and call `onnxruntime.preload_dlls()` first.
- The weights inside these files are CC BY-NC 4.0. Do not commit the files.
"""
    (common.ONNX_DIR / "EXPORT.md").write_text(text)
    manifest = json.dumps(results, indent=2) + "\n"
    (common.ONNX_DIR / "manifest.json").write_text(manifest)
    fixtures = common.FIXTURES / "manifest.json"
    if fixtures.exists():
        content = json.loads(fixtures.read_text()) | {"onnx": results}
        fixtures.write_text(json.dumps(content, indent=2) + "\n")


def main() -> None:
    modalities = sys.argv[1:] or list(common.MODALITIES)
    results = {modality: export(modality) for modality in modalities}
    for modality, result in results.items():
        print(modality, result["size_bytes"], result["max_abs_diff"])
    if set(modalities) == set(common.MODALITIES):
        write_notes(results)


if __name__ == "__main__":
    main()
