"""The files in ``deploy/``, without Docker."""

import json
import re

import pytest
import yaml

from tests.data_tools import ROOT

pytestmark = pytest.mark.unit

DEPLOY = ROOT / "deploy"
SERVICES = {"mlflow", "tfserving", "lorascope-api", "prometheus", "grafana"}


@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load((DEPLOY / "docker-compose.yml").read_text())


@pytest.fixture(scope="module")
def gpu():
    return yaml.safe_load((DEPLOY / "docker-compose.gpu.yml").read_text())


def mounts(service):
    """Source, target and mode of each volume."""
    found = []
    for volume in service["volumes"]:
        # ${NAME:-default} holds a colon of its own.
        volume = re.sub(r"\$\{\w+:-([^}]*)\}", r"\1", volume)
        source, target, *mode = volume.split(":")
        found.append((source, target, mode))
    return found


def test_services(compose):
    assert set(compose["services"]) == SERVICES
    for name, service in compose["services"].items():
        assert "healthcheck" in service, name
        assert ("build" in service) == (name in {"mlflow", "lorascope-api"}), name
        if "build" not in service:
            assert re.search(r":v?\d+\.\d+\.\d+$", service["image"]), f"{name} is not pinned"
    waits_for = compose["services"]["lorascope-api"]["depends_on"]
    assert waits_for == {name: {"condition": "service_healthy"} for name in ("mlflow", "tfserving")}


def test_ports_are_only_open_to_this_machine(compose):
    """Nothing in the stack has a login that would protect it."""
    for name, service in compose["services"].items():
        for port in service["ports"]:
            assert port.startswith("${BIND_ADDRESS:-127.0.0.1}:"), name


def test_volumes(compose):
    expected = {
        "mlflow": {("../outputs/mlflow", "/mlflow"), ("../mlruns", "/import")},
        "tfserving": {("../outputs/serving", "/models"), ("./tfserving", "/etc/tfserving")},
        "lorascope-api": {
            ("../data", "/data"),
            ("~/refs/weights", "/weights"),
            ("../outputs", "/outputs"),
        },
    }
    for name, pairs in expected.items():
        assert {m[:2] for m in mounts(compose["services"][name])} == pairs
    for name, service in compose["services"].items():
        for source, _, mode in mounts(service):
            named = source in compose["volumes"]
            writable = named or source in ("../outputs", "../outputs/mlflow")
            assert mode == ([] if writable else ["ro"]), f"{name}: {source}"
            if source.startswith("./"):
                assert (DEPLOY / source).exists(), source


def test_gpu_override(compose, gpu):
    assert set(gpu["services"]) == {"tfserving", "lorascope-api"}
    cpu_image = compose["services"]["tfserving"]["image"]
    assert gpu["services"]["tfserving"]["image"] == f"{cpu_image}-gpu"
    for service in gpu["services"].values():
        (device,) = service["deploy"]["resources"]["reservations"]["devices"]
        assert device == {"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}
        # Without this, TensorFlow Serving would differ from the encoder by about 1e-2.
        assert service["environment"]["NVIDIA_TF32_OVERRIDE"] == "0"


def test_no_image_gets_weights():
    """Only what .dockerignore lists can be copied at all."""
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    rules = [line for line in lines if line and not line.startswith("#")]
    assert rules[0] == "*"
    allowed = {rule[1:] for rule in rules if rule.startswith("!")}
    assert allowed == {
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "src",
        "deploy/constraints.txt",
        "deploy/mlflow",
    }
    for file in DEPLOY.glob("Dockerfile.*"):
        copied = re.findall(r"^(?:COPY|ADD) (?!--from)(.+) \S+$", file.read_text(), re.MULTILINE)
        sources = {source for line in copied for source in line.split()}
        assert sources and sources <= allowed, file.name
        assert not re.search(r"^USER root", file.read_text(), re.MULTILINE)
    assert not [p for p in (ROOT / "src").rglob("*") if p.suffix in {".npz", ".safetensors", ".pb"}]


def test_tfserving_configurations():
    full, base = (
        (DEPLOY / "tfserving" / name).read_text()
        for name in ("models.config", "models.config.base-only")
    )
    pattern = r'name: "(\w+)"\s+base_path: "([^"]+)"'
    champion = ("encoder_champion", "/models/encoder_champion")
    frozen = ("encoder_base", "/models/encoder_base")
    assert re.findall(pattern, full) == [frozen, champion]
    assert re.findall(pattern, base) == [frozen]
    script = (DEPLOY / "tfserving/entrypoint.sh").read_text()
    assert "--model_config_file_poll_wait_seconds=10" in script
    assert "--monitoring_config_file" in script


def test_prometheus_and_grafana(compose):
    config = yaml.safe_load((DEPLOY / "prometheus/prometheus.yml").read_text())
    jobs = {
        job["job_name"]: (job["static_configs"][0]["targets"], job.get("metrics_path"))
        for job in config["scrape_configs"]
    }
    monitoring = (DEPLOY / "tfserving/monitoring.config").read_text()
    path = re.search(r'path: "([^"]+)"', monitoring).group(1)
    assert jobs == {
        "lorascope-api": (["lorascope-api:8000"], "/metrics"),
        "tfserving": (["tfserving:8501"], path),
        "prometheus": (["localhost:9090"], None),
    }

    provisioning = DEPLOY / "grafana/provisioning"
    sources = yaml.safe_load((provisioning / "datasources/datasources.yml").read_text())
    (source,) = sources["datasources"]
    assert source["url"] == "http://prometheus:9090"
    providers = yaml.safe_load((provisioning / "dashboards/dashboards.yml").read_text())
    folder = providers["providers"][0]["options"]["path"]
    assert ("./grafana/dashboards", folder, ["ro"]) in mounts(compose["services"]["grafana"])

    dashboard = json.loads((DEPLOY / "grafana/dashboards/lorascope.json").read_text())
    panels = dashboard["panels"]
    assert len(panels) >= 5 and len({panel["id"] for panel in panels}) == len(panels)
    assert {panel["datasource"]["uid"] for panel in panels} == {source["uid"]}
    queries = " ".join(target["expr"] for panel in panels for target in panel["targets"])
    for metric in (
        "http_requests_total",
        "http_request_duration_seconds_bucket",
        ":tensorflow:serving:request_latency_bucket",
        ":tensorflow:serving:request_count",
        "/probes/",
    ):
        assert metric in queries


def test_the_example_settings_are_the_defaults():
    """Every variable of the Compose files is in .env.example or set by the Makefile."""
    text = "".join((DEPLOY / f"docker-compose{kind}.yml").read_text() for kind in ("", ".gpu"))
    defaults = dict(re.findall(r"\$\{(\w+):-([^}]*)\}", text))
    example = dict(re.findall(r"^(\w+)=(.*)$", (ROOT / ".env.example").read_text(), re.MULTILINE))
    makefile = (ROOT / "Makefile").read_text()
    for name, value in defaults.items():
        assert example.get(name) == value or f"{name}=$$(" in makefile, name
    assert set(example) - set(defaults) == {"COMPOSE_PROJECT_NAME"}
