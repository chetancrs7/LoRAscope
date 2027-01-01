"""What ``make demo`` leaves behind, while its stack is still running."""

import json

import httpx2
import pytest

from tests.data_tools import ROOT
from tests.stack_tools import address, require_stack

pytestmark = [pytest.mark.integration, pytest.mark.e2e]

DEMO = ROOT / "outputs/demo"


def test_the_demo_left_valid_results():
    require_stack()
    if not DEMO.exists():
        pytest.skip("there are no results of the demo: run `make demo`")
    # The smoke test shortens the lines of other programs, which can cut a character in half.
    assert "SMOKE PASSED" in (DEMO / "smoke.log").read_text(errors="replace")
    answers = {file.name: json.loads(file.read_text()) for file in DEMO.glob("*.json")}
    assert {"cka.json", "run_probes.json"} <= answers.keys()

    run_id = (DEMO / "run_id.txt").read_text().strip()
    found = httpx2.get(
        address("MLFLOW_PORT") + "/api/2.0/mlflow/runs/get", params={"run_id": run_id}, timeout=30
    )
    assert found.raise_for_status().json()["run"]["info"]["status"] == "FINISHED"

    name, version = answers["cka.json"]["adapter_a"].split("@")
    adapter = {"name": name, "version": version}
    condition = {"name": answers["cka.json"]["condition"]}
    same = httpx2.post(
        address("API_PORT") + "/probes/cka",
        json={"adapter_a": adapter, "adapter_b": adapter, "condition": condition},
        timeout=300,
    )
    # The same limit as in scripts/smoke_probes.py: float32 does not give exactly 1.
    per_layer = same.raise_for_status().json()["per_layer"]
    assert per_layer == pytest.approx(dict.fromkeys(per_layer, 1.0), abs=1e-5)
