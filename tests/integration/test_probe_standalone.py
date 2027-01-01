"""``python -m lorascope.probes.run`` as a separate program, on the released weights and EEG."""

import json
import subprocess
import sys

import numpy as np
import pytest

from lorascope.lora import LoRAAdapter, inject_lora, lora_layers
from tests import data_tools
from tests.parity_tools import WEIGHTS, get_encoder, require_weights
from tests.training_tools import CONDITION, smoke_config, subprocess_environment

pytestmark = pytest.mark.integration


def probe(*arguments):
    """Run the command without a GPU, which leaves that to other programs."""
    return subprocess.run(
        [sys.executable, "-m", "lorascope.probes.run", *map(str, arguments)],
        capture_output=True,
        text=True,
        cwd=data_tools.ROOT,
        env={**subprocess_environment(), "CUDA_VISIBLE_DEVICES": "-1"},
        timeout=300,
    )


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    """A saved adapter whose B is random, so that it has an effect."""
    require_weights()
    data_tools.tensor_file(CONDITION, "val")
    folder = tmp_path_factory.mktemp("adapter")
    encoder = inject_lora(get_encoder("eeg", "CPU"), smoke_config(folder).lora)
    rng = np.random.default_rng(0)
    for layer in lora_layers(encoder).values():
        layer.B.assign(rng.normal(scale=0.02, size=layer.B.shape))
    LoRAAdapter.from_encoder("test-adapter", encoder).save(folder / "adapter")
    return folder / "adapter"


def test_the_command_prints_a_summary(adapter, tmp_path):
    result = probe(
        "--adapter", adapter, "--condition", CONDITION, "--cpu", "--output", tmp_path,
        f"encoder_weights={WEIGHTS}", "probes.batch_size=2", "probes.linear_probe.max_windows=12",
        "probes.layer_ablation.enabled=true", "probes.layer_ablation.layer_indices=[0,5]",
        "probes.layer_ablation.batch_size=2",
    )  # fmt: skip
    assert result.returncode == 0, result.stderr[-2000:]
    summary = json.loads(result.stdout)
    assert summary["adapter"] == "test-adapter" and summary["condition"] == CONDITION
    assert summary["windows"] == 12
    metrics = summary["metrics"]
    for name in ("cka/output", "procrustes/output", "jsd/block_5_attention",
                 "linear_probe/accuracy_output", "weight_delta/frobenius/block_0",
                 "ablation/cka_delta_block_0", "ablation/output_cka_delta_block_5"):  # fmt: skip
        assert np.isfinite(metrics[name])
    assert 0 < metrics["cka/output"] < 1 and metrics["weight_delta/frobenius/block_0"] > 0
    names = {path.name for path in (tmp_path / "test-adapter").iterdir()}
    assert {"cka_matrix.npy", "linear_probes.pkl", "ablation.json", "summary.json"} <= names
    assert len(summary["files"]) == len(names)


def test_without_a_gpu_the_command_stops(adapter, tmp_path):
    result = probe("--adapter", adapter, "--condition", CONDITION, "--output", tmp_path)
    assert result.returncode == 1 and "finds no GPU" in result.stderr
    assert not list(tmp_path.iterdir())
