"""The running Docker stack, for the tests that are marked ``e2e``.

Without it these tests are skipped, unless ``LORASCOPE_REQUIRE`` contains "stack": then they fail.
``make docker-up`` starts it. The ports come from ``.env``, as in the Makefile.
"""

import functools
import os

import httpx2

from tests.data_tools import ROOT
from tests.parity_tools import missing

DEFAULTS = {
    "API_PORT": "8000",
    "TFSERVING_REST_PORT": "8501",
    "MLFLOW_PORT": "5000",
    "PROMETHEUS_PORT": "9090",
}


def address(port: str) -> str:
    """The address of the service with this port variable."""
    values = dict(DEFAULTS)
    if (file := ROOT / ".env").is_file():
        lines = (line.split("=", 1) for line in file.read_text().splitlines() if "=" in line)
        values.update({name.strip(): value.strip() for name, value in lines})
    return f"http://localhost:{os.environ.get(port, values[port])}"


@functools.cache
def require_stack() -> None:
    probes = {
        "API_PORT": "/healthz",
        "TFSERVING_REST_PORT": "/v1/models/encoder_base",
        "MLFLOW_PORT": "/health",
    }
    for port, path in probes.items():
        try:
            httpx2.get(address(port) + path, timeout=5).raise_for_status()
        except httpx2.HTTPError as error:
            missing(
                "stack", f"{address(port)}{path} does not answer ({error}): run `make docker-up`"
            )
