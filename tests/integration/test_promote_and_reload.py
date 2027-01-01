"""Promotes an adapter while TensorFlow Serving runs. ``make test-e2e`` runs this.

It changes what the stack serves. If another adapter was served before, that one is promoted again
at the end. Otherwise the promoted adapter stays. The plan marks this test ``gpu``, but it
needs none, so that the stack can be checked on any machine.
"""

import json
import re
import time

import httpx2
import pytest

from lorascope.api.errors import NotFoundError
from lorascope.api.registry import AdapterRegistryClient
from lorascope.api.settings import APISettings
from lorascope.serving.client import TFServingClient
from lorascope.serving.promote import ALIAS, SERVING_MODEL, promote, read_records
from scripts.check_in_process_parity import LIMIT, compare
from tests.data_tools import ROOT
from tests.stack_tools import address, require_stack

pytestmark = [pytest.mark.integration, pytest.mark.e2e]

LIMIT_S = 30.0
SERVING = ROOT / "outputs/serving"
PLACES = {"serving_dir": SERVING / SERVING_MODEL, "records": ROOT / "outputs/promotions.jsonl"}


@pytest.fixture(scope="module")
def settings():
    require_stack()
    return APISettings(tracking_uri=address("MLFLOW_PORT"))


@pytest.fixture(scope="module")
def registry(settings, tmp_path_factory):
    folder = tmp_path_factory.mktemp("adapters")
    client = AdapterRegistryClient(settings.tracking_uri, download_dir=folder)
    yield client
    client.close()


def last_promotion():
    """Name and version of the adapter that is served, or None."""
    records = [r for r in read_records(PLACES["records"]) if r["serving_model"] == SERVING_MODEL]
    return (records[-1]["adapter_name"], records[-1]["adapter_version"]) if records else None


def champion_of(registry, name):
    try:
        return registry.get_adapter(name, alias=ALIAS).version
    except NotFoundError:
        return None


def predictions_served():
    """How many predictions the frozen encoder has made since the server started.

    ``request_count`` would not do: it also counts the health check, every ten seconds.
    """
    url = f"{address('TFSERVING_REST_PORT')}/monitoring/prometheus/metrics"
    pattern = r'^:tensorflow:serving:runtime_latency_count\{model_name="encoder_base".*\} (\S+)$'
    return sum(float(count) for count in re.findall(pattern, httpx2.get(url).text, re.MULTILINE))


def test_a_promotion_is_served_without_a_restart(settings, registry):
    served = last_promotion()
    others = [a for a in registry.list_adapters() if (a.name, a.version) != served]
    if not others:
        pytest.skip("no adapter is registered but the one that is served already")
    chosen = others[0]
    champion = champion_of(registry, chosen.name)

    with TFServingClient(address("TFSERVING_REST_PORT")) as serving:
        assert compare("encoder_base", serving, SERVING, settings) < LIMIT
        before = predictions_served()
        assert before > 0
        try:
            registry.set_alias(chosen.name, chosen.version, ALIAS)
            promotion = promote(registry, chosen.name, **PLACES)
            assert promotion.is_new
            assert json.loads(PLACES["records"].read_text().splitlines()[-1]) == promotion.record
            start = time.monotonic()
            serving.wait_ready(SERVING_MODEL, LIMIT_S, promotion.record["savedmodel_version"])
            print(f"\nserved {time.monotonic() - start:.1f} s after the promotion")
            # The newest version on the disk, with the adapter and output shape in its metadata.
            assert compare(SERVING_MODEL, serving, SERVING, settings) < LIMIT
            # A server that had restarted would count from zero again.
            assert predictions_served() == before
            assert not promote(registry, chosen.name, **PLACES).is_new
        finally:
            if served is not None:
                if champion is None:
                    registry.client.delete_registered_model_alias(chosen.name, ALIAS)
                else:
                    registry.set_alias(chosen.name, champion, ALIAS)
                registry.set_alias(*served, ALIAS)
                back = promote(registry, served[0], **PLACES)
                version = back.record["savedmodel_version"]
                serving.wait_ready(SERVING_MODEL, LIMIT_S, version)
        assert served is None or last_promotion() == served
