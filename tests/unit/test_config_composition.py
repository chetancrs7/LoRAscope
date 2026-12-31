"""The files in ``configs/train`` compose into complete, checked settings."""

import re
import subprocess
import sys

import pytest
from hydra.errors import HydraException
from pydantic import ValidationError

from lorascope.data.config import ConditionConfig, load_condition
from lorascope.lora import LoRAConfig, load_lora_config
from lorascope.training.config import load_config
from tests.data_tools import CONFIGS as DATA_CONFIGS
from tests.data_tools import ROOT

pytestmark = pytest.mark.unit

TRAIN = ROOT / "configs/train"
BASE = TRAIN / "base.yaml"
FIRST = next(iter(DATA_CONFIGS))


def test_every_condition_has_a_training_config():
    assert {path.stem for path in TRAIN.glob("*.yaml")} == {"base", "smoke", *DATA_CONFIGS}


@pytest.mark.parametrize("condition", DATA_CONFIGS)
def test_configs_compose(condition):
    general = load_config(BASE, condition=condition)
    config = load_config(TRAIN / f"{condition}.yaml", f"condition={condition}")
    for composed in (general, config):
        assert isinstance(composed.data, ConditionConfig)
        assert isinstance(composed.lora, LoRAConfig)
        assert composed.condition == condition
        assert composed.data == load_condition(DATA_CONFIGS[condition])
        assert composed.lora == load_lora_config(ROOT / f"configs/lora/{condition}.yaml")
        text = composed.to_yaml()
        assert "???" not in text and "${" not in text
        assert re.fullmatch(rf"outputs/checkpoints/{condition}/\d{{8}}-\d{{6}}",
                            composed.checkpoint_dir)  # fmt: skip
        assert composed.tracking.experiment_name == f"lorascope/{condition}"
        assert composed.tracking.run_name == f"{condition}-r8-a16.0-s42"
        assert composed.tracking.register_name == f"lorascope-{condition}"


def test_overrides_reach_the_nested_settings():
    config = load_config(
        TRAIN / "fnirs_walking.yaml",
        "lora.rank=4",
        seed=7,
        aux_head={"lr": 1e-3},
        **{"tracking.tracking_uri": "file:./it's here", "tracking.extra_aliases": ["a", "b"]},
    )
    assert (config.lora.rank, config.seed) == (4, 7)
    assert config.aux_head is not None and config.aux_head.lr == 1e-3
    assert config.tracking.tracking_uri == "file:./it's here"
    assert config.tracking.extra_aliases == ("a", "b")
    assert config.tracking.run_name == "fnirs_walking-r4-a16.0-s7"


def test_the_smoke_run_cannot_replace_a_trained_adapter():
    smoke = load_config(TRAIN / "smoke.yaml")
    real = load_config(TRAIN / f"{smoke.condition}.yaml")
    assert smoke.max_steps == 20
    assert smoke.tracking.experiment_name != real.tracking.experiment_name
    assert smoke.tracking.register_name != real.tracking.register_name


@pytest.mark.parametrize(
    "override",
    [
        "+extra=1",
        "+lora.extra=1",
        "+data.extra=1",
        "+objective.extra=1",
        "+tracking.extra=1",
        "precision=mixed_float16",
        "warmup_steps=2000",
        "seed=-1",
        "objective.mask_ratio=1",
        "objective._target_=os.system",
        "tracking.register_alias=latest",
        "tracking.extra_aliases=[latest]",
        "tracking.log_model=false",
        "tracking.run_name=../x",
        "data.sampling_rate=0",
        "lora.rank=0",
    ],
)
def test_invalid_settings_are_rejected(override):
    with pytest.raises(ValidationError):
        load_config(BASE, f"condition={FIRST}", override)


def test_unknown_or_missing_choices_are_rejected():
    for arguments in ([], ["condition=nothing"], [f"condition={FIRST}", "sede=1"]):
        with pytest.raises(HydraException):
            load_config(BASE, *arguments)
    with pytest.raises(ValidationError, match="has the data of"):
        load_config(TRAIN / "fnirs_walking.yaml", condition="eeg_rest_pd")


def test_config_hash_covers_what_changes_the_result():
    def value(*overrides):
        return load_config(BASE, f"condition={FIRST}", *overrides).config_hash()

    reference = value()
    assert re.fullmatch("[0-9a-f]{64}", reference)
    for same in ("checkpoint_dir=x", "encoder_weights=x", "tracking.tracking_uri=x",
                 "tracking.experiment_name=x"):  # fmt: skip
        assert value(same) == reference, same
    changes = ("seed=1", "lr=1e-3", "lora.rank=4", "objective.loss=smooth_l1", "data.windows=[]")
    hashes = {value(change) for change in changes[:-1]}
    assert len(hashes | {reference}) == len(changes)


def test_the_logged_config_gives_the_same_settings(tmp_path):
    config = load_config(BASE, condition=FIRST, aux_head={"lr": 1e-3}, seed=3)
    (tmp_path / "config.yaml").write_text(config.to_yaml(), encoding="utf-8")
    assert load_config(tmp_path / "config.yaml") == config
    again = load_config(tmp_path / "config.yaml", checkpoint_dir="elsewhere")
    assert again.checkpoint_dir == "elsewhere"
    assert again.config_hash() == config.config_hash()
    assert load_config(tmp_path / "config.yaml", "seed=4").config_hash() != config.config_hash()


def test_the_command_prints_the_settings():
    command = [sys.executable, "-m", "lorascope.training.config", "-c", str(BASE)]
    result = subprocess.run(
        [*command, f"condition={FIRST}"], capture_output=True, text=True, check=True
    )
    assert f"condition: {FIRST}\n" in result.stdout
    assert "???" not in result.stdout
