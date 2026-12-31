"""Prints the parity table after a run that compared the encoder with its reference."""

import os
import sys

# Before MLflow is imported: it would report its usage to its developers.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")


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
