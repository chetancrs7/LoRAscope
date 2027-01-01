"""The rules for the files in ``.github``: see docs/ci.md."""

import os
import re
import shutil
import subprocess
import sys

import pytest
import yaml

from tests.data_tools import ROOT

pytestmark = pytest.mark.unit

GITHUB = ROOT / ".github"
WORKFLOWS = sorted((GITHUB / "workflows").iterdir())
PINNED = re.compile(r"^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+@[0-9a-f]{40}$")
LABEL = "github.event.label.name == 'run-gpu-parity'"


def workflow(name):
    loaded = yaml.safe_load((GITHUB / "workflows" / name).read_text(encoding="utf-8"))
    loaded["on"] = loaded.pop(True)  # YAML 1.1 reads the key "on" as a boolean
    return loaded


def steps(loaded):
    return [step for job in loaded["jobs"].values() for step in job["steps"]]


def commands(loaded, *jobs):
    """Every command line of the jobs, with single spaces."""
    lines = []
    for job in jobs or loaded["jobs"]:
        for step in loaded["jobs"][job]["steps"]:
            lines += step.get("run", "").replace("\\\n", " ").splitlines()
    return [" ".join(line.split()) for line in lines]


def test_the_workflows_are_the_described_ones():
    assert [path.name for path in WORKFLOWS] == ["ci.yml", "gpu-parity.yml"]


def test_jobs():
    ci = workflow("ci.yml")
    assert ci["on"] == {"push": {"branches": ["main"]}, "pull_request": {"branches": ["main"]}}
    assert {name: set(job.get("needs", [])) for name, job in ci["jobs"].items()} == {
        "lint": set(),
        "typecheck": set(),
        "test": {"lint", "typecheck"},
        "build": {"lint", "typecheck", "test"},
        "savedmodel-export": {"test"},
    }
    assert {job["runs-on"] for job in ci["jobs"].values()} == {"ubuntu-latest"}
    assert ci["concurrency"] == {
        "group": "ci-${{ github.workflow }}-${{ github.ref }}",
        "cancel-in-progress": True,
    }


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_actions_are_pinned(path):
    used = [step["uses"] for step in steps(workflow(path.name)) if "uses" in step]
    assert used
    assert [action for action in used if not PINNED.match(action)] == []
    assert {action.split("/")[0] for action in used} <= {"actions", "docker"}
    # The comment names the release. Dependabot updates it together with the commit.
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if "uses:" in line]
    assert len(lines) == len(used)
    assert [
        line for line in lines if not re.search(r"@[0-9a-f]{40}  # v\d+\.\d+\.\d+$", line)
    ] == []


def test_one_commit_per_action():
    used = {
        step["uses"] for path in WORKFLOWS for step in steps(workflow(path.name)) if "uses" in step
    }
    assert len({action.split("@")[0] for action in used}) == len(used)


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_a_pull_request_gets_no_rights(path):
    loaded, text = workflow(path.name), path.read_text(encoding="utf-8")
    assert loaded["permissions"] == {"contents": "read"}
    assert not any("permissions" in job for job in loaded["jobs"].values())
    assert "pull_request_target" not in text
    assert "secrets." not in text and "secrets[" not in text


def test_images_are_not_pushed():
    builds = [step for step in steps(workflow("ci.yml")) if "build-push" in step.get("uses", "")]
    files = [step["with"]["file"] for step in builds]
    assert files == ["deploy/Dockerfile.api", "deploy/Dockerfile.mlflow"]
    assert all((ROOT / file).is_file() for file in files)
    assert all(step["with"]["push"] is False for step in builds)
    assert len({step["with"]["cache-to"] for step in builds}) == 2
    assert not any("outputs" in step["with"] or "login" in step["uses"] for step in builds)


def test_ci_runs_only_unit_tests():
    ci = workflow("ci.yml")
    tests = [command for command in commands(ci) if "pytest" in command]
    assert len(tests) == 2
    assert all(re.findall(r" -m (\S+)", test) == ["unit"] for test in tests)
    assert tests[1].endswith(" tests/unit/test_serving_export.py")
    forbidden = re.compile(r"\b(dvc|mlflow|compose|refs|make|curl|wget|docker)\b")
    assert [command for command in commands(ci) if forbidden.search(command)] == []


def test_make_runs_the_same_commands():
    environment = {name: value for name, value in os.environ.items() if not name.startswith("MAKE")}
    targets = ["ci-lint", "ci-typecheck", "ci-test"]
    printed = subprocess.run(
        ["make", "-n", "PYTHON=python", *targets],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    local = [" ".join(line.split()) for line in printed.replace("\\\n", " ").splitlines()]
    local = [
        line.removeprefix("CUDA_VISIBLE_DEVICES=-1 ").removeprefix("python -m ")
        for line in local
        if re.search(r"python -m (ruff|mypy|pytest)", line)
    ]
    expected = commands(workflow("ci.yml"), "lint", "typecheck", "test")
    expected = [
        line.replace(" --cov-report=xml", "")
        for line in expected
        if line.startswith(("ruff", "mypy", "pytest"))
    ]
    assert local == expected and len(local) == 4


def test_gpu_workflow_needs_the_label():
    gpu = workflow("gpu-parity.yml")
    assert gpu["on"] == {"pull_request": {"types": ["labeled"]}, "workflow_dispatch": None}
    (job,) = gpu["jobs"].values()
    assert job["if"] == f"{LABEL} || github.event_name == 'workflow_dispatch'"
    assert job["runs-on"] == ["self-hosted", "gpu"]
    assert gpu["env"]["LORASCOPE_REQUIRE"] == "weights,gpu"
    tests = [command for command in commands(gpu) if command.startswith("pytest")]
    assert tests == ["pytest -m parity --maxfail=1 -v", "pytest -m gpu --maxfail=1 -v"]


def test_dependabot():
    loaded = yaml.safe_load((GITHUB / "dependabot.yml").read_text(encoding="utf-8"))
    updates = {entry["package-ecosystem"]: entry for entry in loaded["updates"]}
    assert loaded["version"] == 2
    folders = {name: entry["directory"] for name, entry in updates.items()}
    assert folders == {"pip": "/", "github-actions": "/", "docker": "/deploy"}
    for entry in updates.values():
        assert entry["schedule"] == {"interval": "weekly"}
        assert entry["open-pull-requests-limit"] == 5
    group = updates["pip"]["groups"]["python-minor"]
    assert group == {"patterns": ["*"], "update-types": ["minor", "patch"]}


@pytest.mark.parametrize(
    ("file", "sections"),
    [
        (
            "pull_request_template.md",
            ["What does this PR do?", "Why?", "How was it tested?", "Checklist"],
        ),
        (
            "ISSUE_TEMPLATE/bug_report.md",
            [
                "Description",
                "Reproduction",
                "Expected behaviour",
                "Actual behaviour",
                "Environment",
            ],
        ),
        ("ISSUE_TEMPLATE/feature_request.md", ["Motivation", "Proposal", "Alternatives"]),
    ],
)
def test_templates(file, sections):
    text = (GITHUB / file).read_text(encoding="utf-8")
    assert re.findall(r"^## (.+)$", text, flags=re.MULTILINE) == sections
    if file.startswith("ISSUE_TEMPLATE"):
        assert {"name", "about"} <= yaml.safe_load(text.split("---")[1]).keys()


# The rules of tests/conftest.py, tried out on a small project


def run_pytest(folder, test, *arguments):
    (folder / "tests").mkdir()
    for file in ("pyproject.toml", "tests/conftest.py"):
        shutil.copy(ROOT / file, folder / file)
    (folder / "data").mkdir()
    (folder / "data/manifest.json").write_text("{}")
    (folder / "tests/test_it.py").write_text(f"import socket, pytest\n\n{test}\n")
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *arguments]
    result = subprocess.run(command, cwd=folder, text=True, capture_output=True, check=False)
    return result.returncode, result.stdout + result.stderr


def test_unit_selects_no_other_tests(tmp_path):
    others = ("integration", "gpu", "e2e", "parity", "slow")
    test = "@pytest.mark.unit\ndef test_unit(): pass\n" + "".join(
        f"@pytest.mark.integration\n@pytest.mark.{name}\ndef test_{name}(): pass\n"
        for name in others
    )
    code, output = run_pytest(tmp_path, test, "-m", "unit", "--collect-only")
    assert code == 0
    assert re.findall(r"::(\w+)", output) == ["test_unit"]


@pytest.mark.parametrize(
    ("markers", "message"),
    [
        ([], "needs one of the markers unit and integration"),
        (["slow"], "needs one of the markers unit and integration"),
        (["unit", "integration"], "needs one of the markers unit and integration"),
        (["unit", "gpu"], "is a unit test and cannot be ['gpu']"),
        (["unit", "parity"], "is a unit test and cannot be ['parity']"),
    ],
)
def test_wrong_markers_stop_the_tests(tmp_path, markers, message):
    decorators = "".join(f"@pytest.mark.{marker}\n" for marker in markers)
    code, output = run_pytest(tmp_path, f"{decorators}def test_it(): pass")
    assert code == pytest.ExitCode.USAGE_ERROR
    assert message in output


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("open('data/manifest.json')", "data/manifest.json, which CI does not have"),
        ("__import__('os').listdir('data')", "data, which CI does not have"),
        ("socket.create_connection(('127.0.0.1', 5000), 1)", "a unit test connects to"),
        ("open('pyproject.toml')", None),
        ("pytest.raises(OSError, open, 'data/missing')", None),
    ],
)
def test_unit_tests_cannot_use_what_ci_does_not_have(tmp_path, statement, message):
    # Not even where the code under test handles errors
    body = f"    try:\n        {statement}\n    except Exception:\n        pass"
    code, output = run_pytest(tmp_path, f"@pytest.mark.unit\ndef test_it():\n{body}")
    assert code == (1 if message else 0), output
    assert message is None or message in output
