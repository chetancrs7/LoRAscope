"""Keeps unit tests independent of the machine, and prints the parity table.

CI runs the unit tests on a machine without model weights, recordings, a GPU or an MLflow store. A
unit test that uses one of them would be skipped there, or fail, without anybody noticing here. So
it fails on every machine.
"""

import os
import socket
import sys
from pathlib import Path

import pytest

# Before MLflow is imported: it would report its usage to its developers.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

ROOT = Path(__file__).parents[1]
#: What a fresh checkout on another machine does not have, or has without content
LOCAL_ONLY = tuple(
    f"{folder}{os.sep}"
    for folder in (Path.home() / "refs", *(ROOT / n for n in ("data", "mlruns", "outputs")))
)
#: Markers that a unit test cannot have
NOT_UNIT = {"integration", "slow", "gpu", "parity", "e2e"}

_in_unit_test = False


def _audit(event, args):
    """Python calls this for every file that it opens and every connection."""
    if not _in_unit_test:
        return
    if event in ("open", "os.listdir", "os.scandir") and isinstance(args[0], str | bytes | Path):
        path = os.path.abspath(os.fsdecode(args[0]))
        # The Python environment may be in one of these folders. A file that is missing here too
        # makes no difference: MLflow, for example, looks everywhere for a Git repository.
        if (
            f"{path}{os.sep}".startswith(LOCAL_ONLY)
            and not path.startswith(sys.prefix)
            and os.path.exists(path)
        ):
            pytest.fail(f"a unit test uses {path}, which CI does not have: mark it integration")
    elif event == "socket.connect" and args[0].family != socket.AF_UNIX and args[1][1] != 9:
        # Nobody answers on port 9. Tests of a server that is down use it.
        pytest.fail(f"a unit test connects to {args[1]}: mark it integration")


sys.addaudithook(_audit)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item):
    # Around the whole test, because fixtures of a module run before those of the function.
    global _in_unit_test
    _in_unit_test = item.get_closest_marker("unit") is not None
    try:
        return (yield)
    finally:
        _in_unit_test = False


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Every test is either a unit or an integration test."""
    for item in items:
        markers = {marker.name for marker in item.iter_markers()}
        if ("unit" in markers) == ("integration" in markers):
            raise pytest.UsageError(f"{item.nodeid} needs one of the markers unit and integration")
        if "unit" in markers and (others := markers & NOT_UNIT):
            raise pytest.UsageError(f"{item.nodeid} is a unit test and cannot be {sorted(others)}")


def pytest_terminal_summary(terminalreporter):
    tests = sys.modules.get("test_encoder_parity")
    tools = sys.modules.get("tests.parity_tools")
    if tests is None or tools is None:
        return
    limits = (tests.ABSOLUTE, tests.RELATIVE, tests.ATTENTION)
    if table := tools.report_table(limits):
        terminalreporter.section("parity with the PyTorch reference")
        for line in table:
            terminalreporter.write_line(line)
