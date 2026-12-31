"""Dump the PyTorch checkpoint to one ``.npz`` file that TensorFlow code can read.

Run in the ``ref-torch`` environment:

    python scripts/reference/dump_weights.py

The file holds every tensor of the checkpoint under its PyTorch name, plus:

- ``__config__``: a JSON string with the settings that the TensorFlow port needs
- ``__table__/<name>``: constants that the reference computes from brain atlases when it
  builds an input layer, and that the checkpoint therefore does not contain

It is written next to the other weights, outside the Git repository.
"""

import json

import common
import numpy as np
import torch
from safetensors.numpy import load_file


def input_layer_settings(modality: str, tokenizer: dict, spec: dict, checkpoint: dict) -> dict:
    """The settings of one modality's input layer."""
    weights = f"tokenizers.{modality}.input_proj.module"
    space, time = tokenizer["patchifiers"]["space"], tokenizer["patchifiers"]["time"]
    space_embed, time_embed = space["pos_embed"], time["pos_embed"]
    projection = tokenizer["input_proj"]
    settings = {
        "sample_rate": spec["frequency"],
        "patch_samples": time["patch_size"],
        "projection": projection["name"],
        "position_encoding": space_embed["name"],
        "coordinate_scale": space_embed["coordinate_scale"],
        "interpolate_regions": space_embed.get("interpolate", False),
        "time_start_seconds": time_embed["start_seconds"],
        "channels_per_patch": 2 if space["name"] == "SourceDetectorPairs" else 1,
    }
    assert time_embed["name"] == "TimeInSeconds" and time_embed["token_time"] == "center"
    assert space_embed["unknown_position"] is True
    if projection["name"] == "ConvStackPatchCnn":
        settings["conv"] = {
            key: projection[key] for key in ("kernel_sizes", "strides", "paddings", "groups")
        }
        settings["conv"]["channels"] = checkpoint[f"{weights}.layers.0.weight"].shape[0]
    if projection["name"] == "PatchLayers":
        settings["area_rank"] = checkpoint[f"{weights}.weight"].shape[-1]
    if modality == "fnirs":
        assert space["pairs_per_patch"] == 1
    return settings


def main() -> None:
    release = common.release_config()
    brain = release["brain_model_config"]
    assert brain["encoder"]["causal"] is False and brain["encoder"]["pos_embed"] == "none"

    checkpoint = load_file(common.WEIGHTS / "model.safetensors")
    arrays: dict[str, np.ndarray] = dict(checkpoint)
    norm_eps = set()
    group_norm_eps = set()
    seen: set[str] = set()

    for modality in common.MODALITIES:
        encoder = common.load_reference(modality)
        # The tensors that the reference really runs with must be the checkpoint's.
        for name, tensor in encoder.model.state_dict().items():
            np.testing.assert_array_equal(tensor.numpy(), checkpoint[name], err_msg=name)
            seen.add(name)
        for module in encoder.modules():
            if isinstance(module, torch.nn.RMSNorm):
                norm_eps.add(module.eps)
            elif isinstance(module, torch.nn.GroupNorm):
                group_norm_eps.add(module.eps)

        tokenizer = encoder.model.tokenizers[modality]
        if modality == "fmri":
            patchifier = tokenizer.patchifiers["space"]
            n_grayordinates = release["feature_specs"]["fmri"]["shape"][0]
            arrays["__table__/fmri.patch_indices"] = (
                patchifier.patch_indices(n_grayordinates).numpy().astype(np.int32)
            )
            arrays["__table__/fmri.patch_centroids"] = patchifier.patch_centroids().numpy()
            arrays["__table__/fmri.n_cortical_patches"] = np.int32(
                len(patchifier._cortex_centroids())
            )
        space = tokenizer.encoder_pos_embeds["space"]
        if getattr(space, "region_centroids", None) is not None:
            arrays[f"__table__/{modality}.region_centroids"] = space.region_centroids.numpy()
        print(f"{modality}: {len(encoder.model.state_dict())} tensors match the checkpoint")

    assert seen == set(checkpoint), sorted(set(checkpoint) - seen)
    assert len(norm_eps) == len(group_norm_eps) == 1

    config = {
        "model_name": common.MODEL_NAME,
        "model_revision": common.model_revision(),
        "reference_commit": common.reference_commit(),
        "dim": brain["encoder_dim"],
        "depth": brain["encoder"]["depth"],
        "heads": brain["encoder"]["heads"],
        "mlp_dim": checkpoint["encoder.layers.0.feed_forward.w1.weight"].shape[0],
        "n_register_tokens": brain["n_register_tokens"],
        "norm_eps": norm_eps.pop(),
        "group_norm_eps": group_norm_eps.pop(),
        "modalities": {
            modality: input_layer_settings(
                modality,
                brain["tokenizers"][modality],
                release["feature_specs"][modality],
                checkpoint,
            )
            for modality in common.MODALITIES
        },
    }
    arrays["__config__"] = np.array(json.dumps(config))

    common.WEIGHTS_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(common.WEIGHTS_NPZ, **arrays)
    size = common.WEIGHTS_NPZ.stat().st_size / 1e6
    print(f"wrote {common.WEIGHTS_NPZ} ({size:.1f} MB, {len(checkpoint)} checkpoint tensors)")
    for name, array in arrays.items():
        if name.startswith("__table__"):
            print(" ", name, array.shape, array.dtype)


if __name__ == "__main__":
    main()
