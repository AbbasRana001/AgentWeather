import json

import numpy as np
import pandas as pd
import pytest
import requests

from src.agents import drift, graph, hazards, llm, storage
from src.config import CORE_METRICS, DISPLAY_METRICS, EXPECTED_COLUMNS, TARGET_COLS
from src.models import trainers
from src.pipelines import run_agents

T_NOW = pd.Timestamp("2026-06-10 03:00", tz="UTC")
RUN_AT = pd.Timestamp("2026-06-10 03:05", tz="UTC")
HOUR = pd.Timedelta(hours=1)
PRIMARY, SECONDARY = "openai/gpt-oss-120b", "openai/gpt-oss-20b"
CALM = {
    "us_aqi": 80.0,
    "temperature_2m": 25.0,
    "precipitation_mm": 0.0,
    "precipitation_probability": 10.0,
    "relative_humidity_2m": 50.0,
    "uv_index": 3.0,
    "wind_speed_10m": 10.0,
    "wind_direction_10m": 90.0,
}
TARGETS = {t: {"family": "random_forest", "output_idx": None, "val_rmse": 1.0, "artifact": f"rf_{t}.joblib"} for t in TARGET_COLS}


class FakeGroup:
    def __init__(self, store, name):
        self.store, self.name = store, name

    def read(self):
        data = self.store.tables[self.name]
        if isinstance(data, Exception):
            raise data
        return data

    def insert(self, frame, write_options=None):
        if self.name in self.store.failing:
            raise RuntimeError("materialization failed")
        self.store.inserts.append((self.name, frame, write_options))


class FakeStore:
    def __init__(self, failing=(), **tables):
        self.failing = failing
        self.tables = tables
        self.inserts = []
        self.created = {}

    def get_feature_group(self, name, version=None):
        return FakeGroup(self, name) if name in self.tables else None

    def get_or_create_feature_group(self, **kwargs):
        self.created[kwargs["name"]] = kwargs
        return FakeGroup(self, kwargs["name"])

    def inserted(self, name):
        return [frame for table, frame, _ in self.inserts if table == name]


class FakeResponse:
    def __init__(self, status=200, content="Generated text.", finish_reason="stop"):
        self.status_code = status
        self.content = content
        self.finish_reason = finish_reason

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")

    def json(self):
        return {"choices": [{"message": {"content": self.content}, "finish_reason": self.finish_reason}]}


class FakePost:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for name in ("GROQ_API_KEY", "GITHUB_REPOSITORY", "GH_WORKFLOW_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    def blocked(*args, **kwargs):
        raise AssertionError("unexpected network call")

    monkeypatch.setattr(requests, "post", blocked)
    monkeypatch.setattr(requests.Session, "request", blocked)


def use_post(monkeypatch, *responses):
    post = FakePost(*responses)
    monkeypatch.setattr(requests, "post", post)
    return post


def make_features(days=37, drop=(), end=T_NOW):
    stamps = pd.date_range(end=end, periods=days * 24 + 1, freq="h")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.uniform(0.1, 1.0, (len(stamps), len(EXPECTED_COLUMNS))), columns=EXPECTED_COLUMNS)
    frame["timestamp_utc"] = stamps
    frame["source_used"] = "fused"
    frame["is_imputed"] = 0
    frame["is_day"] = stamps.hour.isin(range(1, 13)).astype("int32")
    return frame[~frame["timestamp_utc"].isin(list(drop))].reset_index(drop=True)


def rows_for(hours=24, **overrides):
    return [
        {"target_timestamp_utc": (T_NOW + HOUR * h).isoformat(), **CALM, **overrides} for h in range(1, hours + 1)
    ]


def call_log(*rows):
    return storage.cast_rows(
        "agent_call_log",
        [
            {
                "call_id": str(i),
                "timestamp_utc": stamp,
                "agent_name": agent,
                "model_name": PRIMARY,
                "alert_signature": signature,
                "prompt": "p",
                "response": "r",
                "latency_ms": 1.0,
                "status": status,
                "error_message": "",
            }
            for i, (agent, stamp, status, signature) in enumerate(rows)
        ],
    )


def ledger_for(targets, metrics=DISPLAY_METRICS, value=0.0, issued=None):
    return storage.cast_rows(
        "forecast_ledger",
        [
            {
                "issued_at_utc": issued or stamp - HOUR * 24,
                "target_timestamp_utc": stamp,
                "metric": metric,
                "forecast_value": value,
                "model_family": "random_forest",
                "model_version": 1,
            }
            for stamp in targets
            for metric in metrics
        ],
    )


def run_graph(monkeypatch, store=None, run_at=RUN_AT, dry_run=False, force=False, features=None, log=None, **values):
    store = store or FakeStore()
    if log is not None:
        store.tables["agent_call_log"] = log

    def predict(models_dir, targets, df, rows):
        raw = {**CALM, "wind_dir_sin": 1.0, "wind_dir_cos": 0.0, **values}
        return pd.DataFrame({t: np.full(len(rows), raw[t]) for t in TARGET_COLS})

    monkeypatch.setattr(graph, "predict_bundle", predict)
    context = graph.AgentContext(
        features=make_features() if features is None else features,
        targets=TARGETS,
        models_dir="unused",
        ledger=storage.safe_read_fg(store, "forecast_ledger"),
        call_log=storage.safe_read_fg(store, "agent_call_log"),
        drift_log=storage.safe_read_fg(store, "drift_log"),
        fs=store,
    )
    state = {
        "run_timestamp_utc": run_at.isoformat(),
        "dry_run": dry_run,
        "force_report": force,
        "model_version": 3,
        "pending_llm_logs": [],
    }
    return graph.build_graph(context).invoke(state), store


def test_report_skipped_before_two_utc(monkeypatch):
    result, _ = run_graph(monkeypatch, run_at=pd.Timestamp("2026-06-10 01:00", tz="UTC"))
    assert not result.get("weather_report_text")
    assert result["pending_llm_logs"] == []
    assert len(result["drift_events"]) == 12


def test_delayed_cron_still_produces_daily_report(monkeypatch):
    log = call_log(("weather_report", pd.Timestamp("2026-06-10 00:30", tz="UTC"), "success", ""))
    result, _ = run_graph(monkeypatch, log=log)
    assert result["weather_report_text"]
    assert [e["agent_name"] for e in result["pending_llm_logs"]] == ["weather_report"]


@pytest.mark.parametrize(("status", "runs"), [("success", False), ("fallback", False), ("failed", True)])
def test_daily_report_runs_once(monkeypatch, status, runs):
    log = call_log(("weather_report", pd.Timestamp("2026-06-10 02:10", tz="UTC"), status, ""))
    result, _ = run_graph(monkeypatch, log=log)
    assert bool(result.get("weather_report_text")) is runs


def test_force_report_overrides_schedule(monkeypatch):
    result, _ = run_graph(monkeypatch, run_at=pd.Timestamp("2026-06-10 00:10", tz="UTC"), force=True)
    assert result["weather_report_text"]


def test_alert_routes_to_report_and_logs_accumulate(monkeypatch):
    result, _ = run_graph(monkeypatch, run_at=pd.Timestamp("2026-06-10 01:00", tz="UTC"), us_aqi=220.0)
    assert result["new_alert_triggered"] is True
    assert [e["agent_name"] for e in result["pending_llm_logs"]] == ["alert", "weather_report"]
    assert result["pending_llm_logs"][0]["alert_signature"] == "us_aqi:severe"
    for section in ("General Public", "Sensitive Groups", "Outdoor Workers"):
        assert section in result["alert_text"]


@pytest.mark.parametrize(
    ("values", "metric", "severity"),
    [
        ({"us_aqi": 150.0}, "us_aqi", "warning"),
        ({"us_aqi": 200.0}, "us_aqi", "severe"),
        ({"us_aqi": 300.0}, "us_aqi", "hazardous"),
        ({"temperature_2m": 40.0}, "temperature_2m", "warning"),
        ({"temperature_2m": 44.0}, "temperature_2m", "severe"),
        ({"temperature_2m": 2.0}, "temperature_2m", "warning"),
        ({"temperature_2m": 0.0}, "temperature_2m", "severe"),
        ({"precipitation_mm": 5.0}, "precipitation_mm", "warning"),
        ({"precipitation_probability": 80.0}, "precipitation_mm", "warning"),
        ({"precipitation_mm": 15.0}, "precipitation_mm", "severe"),
        ({"relative_humidity_2m": 85.0, "temperature_2m": 32.0}, "relative_humidity_2m", "warning"),
        ({"relative_humidity_2m": 90.0, "temperature_2m": 35.0}, "relative_humidity_2m", "severe"),
        ({"uv_index": 8.0}, "uv_index", "warning"),
        ({"uv_index": 11.0}, "uv_index", "severe"),
        ({"wind_speed_10m": 40.0}, "wind_speed_10m", "warning"),
        ({"wind_speed_10m": 60.0}, "wind_speed_10m", "severe"),
    ],
)
def test_hazard_severities(values, metric, severity):
    active = hazards.evaluate_hazards(rows_for(**values))
    assert [(h["metric"], h["severity"]) for h in active] == [(metric, severity)]


def test_no_hazard_below_thresholds():
    assert hazards.evaluate_hazards(rows_for()) == []
    assert hazards.evaluate_hazards(rows_for(relative_humidity_2m=95.0)) == []
    assert hazards.alert_signature([]) == ""


def test_hazard_records_peak_hour_and_highest_severity():
    rows = rows_for()
    rows[4]["us_aqi"], rows[9]["us_aqi"], rows[12]["temperature_2m"] = 160.0, 250.0, -1.0
    active = {h["metric"]: h for h in hazards.evaluate_hazards(rows)}
    assert active["us_aqi"]["severity"] == "severe"
    assert active["us_aqi"]["peak_value"] == 250.0
    assert active["us_aqi"]["peak_time_utc"] == rows[9]["target_timestamp_utc"]
    assert pd.Timestamp(active["us_aqi"]["peak_time_pkt"]).hour == (pd.Timestamp(rows[9]["target_timestamp_utc"]).hour + 5) % 24
    assert active["temperature_2m"]["peak_value"] == -1.0
    assert hazards.alert_signature(list(active.values())) == "temperature_2m:severe;us_aqi:severe"


@pytest.mark.parametrize(
    ("aqi", "previous", "hours_ago", "expected"),
    [
        (160.0, None, None, True),
        (160.0, "us_aqi:warning", 2, False),
        (220.0, "us_aqi:warning", 2, True),
        (160.0, "uv_index:warning", 2, True),
        (160.0, "uv_index:warning;us_aqi:warning", 2, False),
        (160.0, "us_aqi:warning", 5.9, False),
        (160.0, "us_aqi:warning", 6, True),
        (80.0, None, None, False),
        (80.0, "us_aqi:warning", 9, False),
    ],
)
def test_alert_deduplication(aqi, previous, hours_ago, expected):
    active = hazards.evaluate_hazards(rows_for(us_aqi=aqi))
    log = call_log() if previous is None else call_log(("alert", RUN_AT - HOUR * hours_ago, "success", previous))
    assert hazards.should_trigger_alert(active, log, RUN_AT) is expected


def test_dedup_ignores_failed_and_other_agents():
    log = call_log(
        ("alert", RUN_AT - HOUR * 5, "fallback", "us_aqi:warning"),
        ("alert", RUN_AT - HOUR, "failed", "us_aqi:severe"),
        ("weather_report", RUN_AT, "success", "us_aqi:severe"),
    )
    assert hazards.should_trigger_alert(hazards.evaluate_hazards(rows_for(us_aqi=160.0)), log, RUN_AT) is False
    assert hazards.should_trigger_alert(hazards.evaluate_hazards(rows_for(us_aqi=220.0)), log, RUN_AT) is True


def test_improvement_or_flapping_does_not_realert():
    severe = ("alert", RUN_AT - HOUR * 3, "success", "us_aqi:severe")
    warning = ("alert", RUN_AT - HOUR * 1, "success", "us_aqi:warning;uv_index:warning")
    assert hazards.should_trigger_alert(hazards.evaluate_hazards(rows_for(us_aqi=199.0)), call_log(severe), RUN_AT) is False
    again = hazards.evaluate_hazards(rows_for(us_aqi=201.0))
    assert hazards.should_trigger_alert(again, call_log(severe, warning), RUN_AT) is False
    assert hazards.should_trigger_alert(hazards.evaluate_hazards(rows_for(us_aqi=310.0)), call_log(severe), RUN_AT) is True


def test_stale_forecast_produces_no_alert_or_report(monkeypatch, caplog):
    result, _ = run_graph(monkeypatch, run_at=RUN_AT + HOUR * 30, force=True, us_aqi=220.0)
    assert result["new_alert_triggered"] is False
    assert not result.get("weather_report_text")
    assert result["pending_llm_logs"] == []
    assert len(result["drift_events"]) == 12
    assert "no forecast hours remain" in caplog.text


def test_alert_and_report_use_only_remaining_hours(monkeypatch):
    result, _ = run_graph(monkeypatch, run_at=RUN_AT + HOUR * 10, force=True, us_aqi=220.0)
    assert len(result["forecast_24h"]) == 24
    assert "Coverage: 15 of 24 hours" in result["weather_report_text"]
    assert pd.Timestamp(result["active_hazards"][0]["peak_time_utc"]) >= T_NOW + HOUR * 10


def test_llm_primary_success(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "key")
    post = use_post(monkeypatch, FakeResponse())
    text, logs = llm.call_llm_with_logging("alert", "prompt", lambda: "template", "us_aqi:warning")
    assert text == "Generated text."
    assert [(e["model_name"], e["status"], e["error_message"]) for e in logs] == [(PRIMARY, "success", "")]
    url, kwargs = post.calls[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert kwargs["timeout"] == 15
    assert kwargs["json"]["temperature"] == 0.3
    assert kwargs["json"]["max_completion_tokens"] == 1200
    assert kwargs["json"]["reasoning_effort"] == "low"


def test_llm_secondary_success_logs_failure(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "key")
    use_post(monkeypatch, requests.Timeout("x" * 900), FakeResponse())
    text, logs = llm.call_llm_with_logging("alert", "prompt", lambda: "template")
    assert text == "Generated text."
    assert [(e["model_name"], e["status"]) for e in logs] == [(PRIMARY, "failed"), (SECONDARY, "success")]
    assert logs[0]["response"] == ""
    assert logs[0]["error_message"] == "x" * 500


@pytest.mark.parametrize("bad", [FakeResponse(500), FakeResponse(content=""), FakeResponse(content=None), FakeResponse(finish_reason="length")])
def test_llm_double_failure_uses_template(monkeypatch, bad):
    monkeypatch.setenv("GROQ_API_KEY", "key")
    use_post(monkeypatch, bad)
    text, logs = llm.call_llm_with_logging("weather_report", "prompt", lambda: "template")
    assert text == "template"
    assert [e["status"] for e in logs] == ["failed", "failed", "fallback"]
    assert all(e["error_message"] for e in logs[:2])
    assert (logs[2]["model_name"], logs[2]["latency_ms"], logs[2]["response"]) == ("template_fallback", 0.0, "template")
    assert len({e["call_id"] for e in logs}) == 3


def test_llm_never_logs_api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret-key\n")
    post = use_post(monkeypatch, ValueError("Invalid header value b'Bearer secret-key'"))
    _, logs = llm.call_llm_with_logging("alert", "prompt", lambda: "template")
    assert post.calls[0][1]["headers"]["Authorization"] == "Bearer secret-key"
    assert [e["status"] for e in logs] == ["failed", "failed", "fallback"]
    assert "secret-key" not in json.dumps(logs)


def test_llm_without_key_goes_straight_to_template():
    text, logs = llm.call_llm_with_logging("alert", "p" * 9000, lambda: "template")
    assert text == "template"
    assert [e["status"] for e in logs] == ["fallback"]
    assert len(logs[0]["prompt"]) == 8000


def test_psi_constant_reference():
    dry = np.zeros(720)
    assert drift.psi(dry, np.zeros(168)) == 0.0
    assert drift.psi(dry, np.full(168, 5.0)) == 0.30


def test_psi_same_and_shifted_distribution():
    rng = np.random.default_rng(1)
    ref = rng.normal(100, 10, 720)
    assert drift.psi(ref, rng.normal(100, 10, 720)) < 0.25
    assert drift.psi(ref, rng.normal(140, 10, 168)) > 0.25


def test_psi_mostly_dry_reference_detects_rain():
    ref = np.zeros(720)
    ref[:36] = 2.0
    live_dry = np.zeros(168)
    live_dry[:8] = 2.0
    assert drift.psi(ref, live_dry) < 0.25
    shifted = drift.psi(ref, np.full(168, 10.0))
    assert np.isfinite(shifted) and shifted > 0.25


@pytest.mark.parametrize("wet_hours", [15, 36, 50])
def test_psi_ordinary_dry_week_is_not_drift(wet_hours):
    ref = np.zeros(720)
    ref[:wet_hours] = 2.0
    assert drift.psi(ref, np.zeros(168)) < 0.25


def drift_inputs(error, hours=48, val_rmse=1.0, metric="us_aqi"):
    features = make_features()
    features[CORE_METRICS] = 0.0
    stamps = [T_NOW - HOUR * h for h in range(hours)]
    ledger = ledger_for(stamps, CORE_METRICS, 0.0)
    ledger.loc[ledger["metric"] == metric, "forecast_value"] = error
    targets = {t: {"val_rmse": val_rmse} for t in TARGET_COLS}
    return features, ledger, targets


def model_events(events):
    return {e["metric"]: e for e in events if e["drift_type"] == "model_drift"}


def test_model_drift_cold_start():
    features, ledger, targets = drift_inputs(error=500.0, hours=23)
    events, retrain = drift.evaluate_drift(features, ledger, storage.cast_rows("drift_log", []), targets, 1, RUN_AT, False)
    assert len(events) == 12
    assert retrain is False
    assert {(e["score"], e["action_taken"]) for e in model_events(events).values()} == {(0.0, "none")}


def test_model_drift_reads_manifest_val_rmse():
    features, ledger, targets = drift_inputs(error=30.0, val_rmse=1.0)
    targets["us_aqi"]["val_rmse"] = 25.0
    events, retrain = drift.evaluate_drift(features, ledger, storage.cast_rows("drift_log", []), targets, 1, RUN_AT, False)
    assert model_events(events)["us_aqi"]["score"] == pytest.approx(30.0 / 25.0)
    assert retrain is False


def test_model_drift_needs_absolute_delta(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GH_WORKFLOW_TOKEN", "token")
    post = use_post(monkeypatch, FakeResponse(204))
    empty = storage.cast_rows("drift_log", [])

    features, ledger, targets = drift_inputs(error=15.9)
    events, retrain = drift.evaluate_drift(features, ledger, empty, targets, 1, RUN_AT, False)
    assert model_events(events)["us_aqi"]["score"] > 1.5
    assert (model_events(events)["us_aqi"]["action_taken"], retrain, post.calls) == ("none", False, [])

    features, ledger, targets = drift_inputs(error=16.1)
    events, retrain = drift.evaluate_drift(features, ledger, empty, targets, 1, RUN_AT, False)
    assert retrain is True
    assert model_events(events)["us_aqi"]["action_taken"] == "retrain_triggered"
    assert [e["action_taken"] for e in events].count("none") == 11
    url, kwargs = post.calls[0]
    assert url == "https://api.github.com/repos/owner/repo/actions/workflows/train.yml/dispatches"
    assert kwargs["json"] == {"ref": "main", "inputs": {"trigger_reason": "drift_detected"}}
    assert kwargs["headers"]["Authorization"] == "Bearer token"
    assert kwargs["headers"]["X-GitHub-Api-Version"] == "2022-11-28"


def test_model_drift_ignores_other_model_versions():
    features, ledger, targets = drift_inputs(error=100.0)
    empty = storage.cast_rows("drift_log", [])
    events, retrain = drift.evaluate_drift(features, ledger, empty, targets, 2, RUN_AT, False)
    assert model_events(events)["us_aqi"]["score"] == 0.0
    assert retrain is False


def test_model_drift_uses_latest_issued_forecast():
    features, ledger, targets = drift_inputs(error=100.0)
    newer = ledger.assign(forecast_value=0.0, issued_at_utc=ledger["issued_at_utc"] + HOUR)
    events, _ = drift.evaluate_drift(
        features, pd.concat([newer, ledger]), storage.cast_rows("drift_log", []), targets, 1, RUN_AT, False
    )
    assert model_events(events)["us_aqi"]["score"] == 0.0


@pytest.mark.parametrize(
    ("hours_ago", "previous_action", "expected"),
    [
        (23, "retrain_triggered", "alert_only_cooldown"),
        (25, "retrain_triggered", "retrain_triggered"),
        (2, "retrain_trigger_failed", "retrain_triggered"),
    ],
)
def test_retrain_cooldown(monkeypatch, hours_ago, previous_action, expected):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GH_WORKFLOW_TOKEN", "token")
    post = use_post(monkeypatch, FakeResponse(204))
    history = storage.cast_rows(
        "drift_log",
        [
            {
                "event_id": "1",
                "timestamp_utc": RUN_AT - HOUR * hours_ago,
                "metric": "us_aqi",
                "drift_type": "data_drift",
                "score": 1.0,
                "threshold": 0.25,
                "action_taken": previous_action,
            }
        ],
    )
    features, ledger, targets = drift_inputs(error=100.0)
    events, retrain = drift.evaluate_drift(features, ledger, history, targets, 1, RUN_AT, False)
    assert model_events(events)["us_aqi"]["action_taken"] == expected
    assert retrain is (expected == "retrain_triggered")
    assert len(post.calls) == int(retrain)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (FakeResponse(204), True),
        (FakeResponse(200), True),
        (FakeResponse(404), False),
        (requests.ConnectionError("down"), False),
    ],
)
def test_dispatch_status_handling(monkeypatch, response, expected):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GH_WORKFLOW_TOKEN", "token")
    use_post(monkeypatch, response)
    assert drift.dispatch_retrain() is expected


def test_dispatch_strips_token_and_survives_invalid_header(monkeypatch, caplog):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GH_WORKFLOW_TOKEN", "secret-token\n")
    post = use_post(monkeypatch, ValueError("Invalid header value b'Bearer secret-token'"))
    assert drift.dispatch_retrain() is False
    assert post.calls[0][1]["headers"]["Authorization"] == "Bearer secret-token"
    assert "secret-token" not in caplog.text


def test_dispatch_without_credentials_sends_nothing():
    features, ledger, targets = drift_inputs(error=100.0)
    events, retrain = drift.evaluate_drift(features, ledger, storage.cast_rows("drift_log", []), targets, 1, RUN_AT, False)
    assert retrain is False
    assert model_events(events)["us_aqi"]["action_taken"] == "retrain_trigger_failed"


@pytest.mark.parametrize(
    ("present", "expected_rows"),
    [([], 192), (range(1, 24), 8), ([h for h in range(1, 24) if h not in (10, 11, 12)], 32)],
)
def test_ledger_self_heals(monkeypatch, present, expected_rows):
    store = FakeStore()
    if len(present):
        store.tables["forecast_ledger"] = ledger_for([T_NOW + HOUR * h for h in present])
    run_graph(monkeypatch, store)
    (written,) = store.inserted("forecast_ledger")
    assert len(written) == expected_rows
    assert set(written["metric"]) == set(DISPLAY_METRICS)
    assert (written["issued_at_utc"] == T_NOW).all()
    expected_hours = {T_NOW + HOUR * h for h in range(1, 25) if h not in present}
    assert set(written["target_timestamp_utc"]) == expected_hours
    assert (written["model_version"] == 3).all()


def test_full_ledger_writes_nothing(monkeypatch):
    store = FakeStore(forecast_ledger=ledger_for([T_NOW + HOUR * h for h in range(1, 25)]))
    run_graph(monkeypatch, store)
    assert store.inserted("forecast_ledger") == []


def test_missing_feature_hours_are_skipped_not_invented(monkeypatch, caplog):
    gap = [T_NOW - HOUR * 3, T_NOW - HOUR * 4]
    result, store = run_graph(monkeypatch, features=make_features(drop=gap))
    stamps = {pd.Timestamp(r["target_timestamp_utc"]) for r in result["forecast_24h"]}
    assert len(stamps) == 22
    assert not stamps & {g + HOUR * 24 for g in gap}
    assert len(store.inserted("forecast_ledger")[0]) == 176
    assert "2026-06-09T23:00" in caplog.text


@pytest.mark.parametrize(
    ("sin_family", "cos_family", "expected"),
    [("lstm", "lstm", "lstm"), ("random_forest", "prophet", "random_forest+prophet")],
)
def test_wind_direction_family(sin_family, cos_family, expected):
    targets = {**TARGETS, "wind_dir_sin": {"family": sin_family}, "wind_dir_cos": {"family": cos_family}}
    rows = graph.ledger_rows(rows_for(1), targets, 1, T_NOW, storage.cast_rows("forecast_ledger", []))
    families = {r["metric"]: r["model_family"] for r in rows}
    assert families["wind_direction_10m"] == expected
    assert families["us_aqi"] == "random_forest"


def lstm_bundle(tmp_path):
    trainers.save_lstm_checkpoint(tmp_path / "lstm_v1.pt", trainers.init_lstm_checkpoint())
    return {
        t: {"family": "lstm", "output_idx": i, "val_rmse": 1.0, "artifact": "lstm_v1.pt"} for i, t in enumerate(TARGET_COLS)
    }


def test_lstm_forecast_covers_next_24_hours(tmp_path):
    rows = graph.compute_forecast(make_features(), lstm_bundle(tmp_path), tmp_path)
    stamps = [pd.Timestamp(r["target_timestamp_utc"]) for r in rows]
    assert stamps == [T_NOW + HOUR * h for h in range(1, 25)]
    assert all(np.isfinite(r[m]) for r in rows for m in DISPLAY_METRICS)
    assert all(0 <= r["wind_direction_10m"] < 360 for r in rows)
    assert all(r["uv_index"] == 0.0 for r in rows if pd.Timestamp(r["target_timestamp_utc"]).hour not in range(1, 13))
    json.dumps(rows)


def test_lstm_forecast_skips_incomplete_windows(tmp_path):
    features = make_features(drop=[T_NOW - HOUR * 30])
    rows = graph.compute_forecast(features, lstm_bundle(tmp_path), tmp_path)
    assert [pd.Timestamp(r["target_timestamp_utc"]) for r in rows] == [T_NOW + HOUR * h for h in range(18, 25)]


def test_lstm_forecast_without_any_window_fails_clearly(tmp_path):
    with pytest.raises(ValueError, match="no usable feature rows"):
        graph.compute_forecast(make_features(drop=[T_NOW - HOUR * 23]), lstm_bundle(tmp_path), tmp_path)


def test_dry_run_has_no_side_effects(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GH_WORKFLOW_TOKEN", "token")
    features = make_features()
    features.loc[features["timestamp_utc"] > T_NOW - pd.Timedelta(days=7), "us_aqi"] = 400.0
    result, store = run_graph(monkeypatch, dry_run=True, force=True, features=features)
    assert store.inserts == [] and store.created == {}
    assert result["retrain_triggered"] is False
    actions = {(e["metric"], e["drift_type"]): e["action_taken"] for e in result["drift_events"]}
    assert actions["us_aqi", "data_drift"] == "dry_run"


def test_live_run_writes_twelve_drift_rows(monkeypatch):
    _, store = run_graph(monkeypatch)
    (written,) = store.inserted("drift_log")
    assert len(written) == 12
    assert set(written["drift_type"]) == {"data_drift", "model_drift"}
    assert written["event_id"].is_unique


@pytest.mark.parametrize("table", ["forecast_ledger", "drift_log"])
def test_failed_write_does_not_stop_the_graph(monkeypatch, table):
    result, store = run_graph(monkeypatch, FakeStore(failing=(table,)), us_aqi=320.0)
    assert result["alert_text"] and result["weather_report_text"]
    assert len(result["drift_events"]) == 12
    assert len(result["pending_llm_logs"]) == 2
    assert store.inserted(table) == []


def test_safe_read_missing_and_unmaterialized():
    store = FakeStore(drift_log=RuntimeError("No data found for featuregroup x.drift_log_1"))
    for name in ("forecast_ledger", "drift_log"):
        frame = storage.safe_read_fg(store, name)
        assert frame.empty
        assert "metric" in frame.columns


def test_safe_read_propagates_outages():
    store = FakeStore(agent_call_log=ConnectionError("service unavailable"))
    with pytest.raises(ConnectionError):
        storage.safe_read_fg(store, "agent_call_log")


def test_safe_read_normalizes_timestamps():
    naive = ledger_for([T_NOW])
    for col in ("issued_at_utc", "target_timestamp_utc"):
        naive[col] = naive[col].dt.tz_localize(None)
    frame = storage.safe_read_fg(FakeStore(forecast_ledger=naive), "forecast_ledger")
    assert (frame["target_timestamp_utc"] == T_NOW).all()


def test_insert_casts_types_and_waits():
    store = FakeStore()
    row = call_log(("alert", T_NOW, "success", "")).iloc[0].to_dict()
    storage.insert_rows(store, "agent_call_log", [{**row, "error_message": None, "latency_ms": 5}])
    name, frame, options = store.inserts[0]
    assert name == "agent_call_log"
    assert frame["error_message"].tolist() == [""]
    assert frame["latency_ms"].dtype == "float64"
    assert options == {"wait_for_job": True}
    created = store.created["agent_call_log"]
    assert created["online_enabled"] is False
    assert (created["version"], created["primary_key"], created["event_time"]) == (1, ["call_id"], "timestamp_utc")
    assert ledger_for([T_NOW])["model_version"].dtype == "int32"


def run_cli(monkeypatch, store, flags):
    end = pd.Timestamp.now(tz="UTC").floor("h")
    bundle = run_agents.Bundle(targets=TARGETS, models_dir="unused", version=3)

    class Project:
        def get_feature_store(self):
            return store

    monkeypatch.setattr(run_agents.dataset, "connect_project", Project)
    monkeypatch.setattr(run_agents.dataset, "read_features", lambda project: make_features(days=60, end=end))
    monkeypatch.setattr(run_agents, "load_bundle", lambda project, local: bundle)
    monkeypatch.setattr(
        graph,
        "predict_bundle",
        lambda d, t, df, rows: pd.DataFrame({c: np.full(len(rows), 1.0) for c in TARGET_COLS}),
    )
    run_agents.main(flags)


@pytest.mark.parametrize(("flags", "logged"), [(["--force-report"], True), (["--force-report", "--dry-run"], False)])
def test_cli_flushes_llm_logs_only_when_live(monkeypatch, capsys, flags, logged):
    store = FakeStore()
    run_cli(monkeypatch, store, flags)
    assert bool(store.inserted("agent_call_log")) is logged
    assert bool(store.inserts) is logged
    out = capsys.readouterr().out
    assert "us_aqi" in out and "data_drift" in out


@pytest.mark.parametrize("table", ["forecast_ledger", "drift_log", "agent_call_log"])
def test_cli_keeps_other_writes_and_exits_nonzero_on_failed_write(monkeypatch, capsys, table):
    store = FakeStore(failing=(table,))
    with pytest.raises(SystemExit) as stopped:
        run_cli(monkeypatch, store, ["--force-report"])
    assert table in str(stopped.value)
    written = {name for name, _, _ in store.inserts}
    assert written == {"forecast_ledger", "drift_log", "agent_call_log"} - {table}
    assert "WEATHER REPORT" in capsys.readouterr().out


def test_cli_local_bundle_requires_dry_run():
    with pytest.raises(SystemExit):
        run_agents.parse_args(["--local-bundle", "artifacts/model_bundle"])
    args = run_agents.parse_args(["--dry-run", "--local-bundle", "artifacts/model_bundle"])
    assert str(args.local_bundle).endswith("model_bundle")


def test_load_local_bundle(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"targets": TARGETS}), encoding="utf-8")
    bundle = run_agents.load_bundle(None, tmp_path)
    assert bundle.targets == TARGETS
    assert bundle.models_dir == tmp_path / "models"
    assert bundle.version == 0
