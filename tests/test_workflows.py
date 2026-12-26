import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.agents import drift

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
TIMEOUTS = {"hourly.yml": 15, "train.yml": 25, "ci.yml": 10}
INPUT_EXPRESSION = re.compile(r"\$\{\{[^}]*\binputs\b")


def load(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def triggers(workflow):
    # YAML 1.1 reads the bare key "on" as a boolean
    return workflow[True]


def job(workflow):
    (only,) = workflow["jobs"].values()
    return only


def run_blocks(workflow):
    return [step["run"] for step in job(workflow)["steps"] if "run" in step]


def step_index(workflow, command):
    (index,) = [i for i, step in enumerate(job(workflow)["steps"]) if command in step.get("run", "")]
    return index


def secret(name):
    return f"${{{{ secrets.{name} }}}}"


@pytest.mark.parametrize("name", TIMEOUTS)
def test_workflow_baseline(name):
    workflow = load(name)
    assert workflow["permissions"] == {"contents": "read"}
    assert job(workflow)["runs-on"] == "ubuntu-latest"
    assert job(workflow)["timeout-minutes"] == TIMEOUTS[name]
    assert "permissions" not in job(workflow)

    checkout, setup = job(workflow)["steps"][:2]
    assert checkout["uses"] == "actions/checkout@v6"
    assert setup["uses"] == "actions/setup-python@v6"
    assert setup["with"] == {"python-version": "3.12", "cache": "pip"}
    assert "pip install -r requirements.txt" in run_blocks(workflow)[0]


@pytest.mark.parametrize("name", TIMEOUTS)
def test_no_input_interpolation_in_run_blocks(name):
    assert not [run for run in run_blocks(load(name)) if INPUT_EXPRESSION.search(run)]


def test_hourly_triggers_and_concurrency():
    workflow = load("hourly.yml")
    assert triggers(workflow)["schedule"] == [{"cron": "5 * * * *"}]
    force_report = triggers(workflow)["workflow_dispatch"]["inputs"]["force_report"]
    assert force_report["type"] == "boolean"
    assert force_report["default"] is False
    assert force_report["required"] is False
    assert workflow["concurrency"] == {"group": "hourly-pipeline", "cancel-in-progress": False, "queue": "max"}


def test_hourly_ingests_before_agents():
    workflow = load("hourly.yml")
    ingest = step_index(workflow, "python -m src.pipelines.run_ingestion --mode hourly")
    agents = step_index(workflow, "python -m src.pipelines.run_agents")
    assert ingest < agents
    for index in (ingest, agents):
        assert not {"if", "continue-on-error"} & job(workflow)["steps"][index].keys()


def test_hourly_force_report_is_conditional():
    workflow = load("hourly.yml")
    step = job(workflow)["steps"][step_index(workflow, "python -m src.pipelines.run_agents")]
    assert step["env"] == {"FORCE_REPORT": "${{ inputs.force_report }}"}
    assert [line.strip() for line in step["run"].splitlines()] == [
        'if [ "${FORCE_REPORT}" = "true" ]; then',
        "python -m src.pipelines.run_agents --force-report",
        "else",
        "python -m src.pipelines.run_agents",
        "fi",
    ]


def test_hourly_env():
    names = (
        "OPENWEATHER_API_KEY",
        "HOPSWORKS_API_KEY",
        "HOPSWORKS_PROJECT",
        "GROQ_API_KEY",
        "GH_WORKFLOW_TOKEN",
    )
    expected = {name: secret(name) for name in names}
    expected["GITHUB_REPOSITORY"] = "${{ github.repository }}"
    assert job(load("hourly.yml"))["env"] == expected


def test_train_triggers_and_concurrency():
    workflow = load("train.yml")
    assert triggers(workflow)["schedule"] == [{"cron": "20 0 * * *"}]
    trigger_reason = triggers(workflow)["workflow_dispatch"]["inputs"]["trigger_reason"]
    assert trigger_reason["type"] == "string"
    assert trigger_reason["default"] == "manual"
    assert trigger_reason["required"] is False
    assert workflow["concurrency"] == {"group": "training-pipeline", "cancel-in-progress": False}


def test_train_runs_training_with_least_privilege():
    workflow = load("train.yml")
    log_reason = step_index(workflow, 'echo "Trigger reason: ${TRIGGER_REASON:-scheduled}"')
    assert log_reason <= step_index(workflow, "python -m src.pipelines.run_training")
    assert job(workflow)["env"] == {
        "HOPSWORKS_API_KEY": secret("HOPSWORKS_API_KEY"),
        "HOPSWORKS_PROJECT": secret("HOPSWORKS_PROJECT"),
        "TRIGGER_REASON": "${{ inputs.trigger_reason }}",
    }


def test_drift_dispatch_matches_train_workflow(monkeypatch):
    sent = {}

    def fake_post(url, json, **kwargs):
        sent.update(url=url, body=json)
        return SimpleNamespace(status_code=204)

    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GH_WORKFLOW_TOKEN", "token")
    monkeypatch.setattr(drift.requests, "post", fake_post)
    assert drift.dispatch_retrain()

    target = re.search(r"/actions/workflows/([^/]+)/dispatches$", sent["url"]).group(1)
    declared = triggers(load(target))["workflow_dispatch"]["inputs"]
    assert sent["body"]["inputs"].keys() <= declared.keys()


def test_ci_runs_lint_and_tests_without_secrets():
    workflow = load("ci.yml")
    assert triggers(workflow) == {"push": {"branches": ["main"]}, "pull_request": {"branches": ["main"]}}
    assert {"ruff check src tests dashboard", "pytest -q"} <= set(run_blocks(workflow))
    assert "secrets" not in (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
