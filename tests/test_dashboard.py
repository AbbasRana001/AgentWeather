import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard import transforms as tf
from src import config
from src.agents import hazards

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
NOW = pd.Timestamp("2026-06-10 03:20", tz="UTC")
HOUR = pd.Timedelta(hours=1)
VALUES = {
    "us_aqi": 80.0,
    "temperature_2m": 25.0,
    "precipitation_mm": 0.5,
    "precipitation_probability": 10.0,
    "relative_humidity_2m": 50.0,
    "uv_index": 3.0,
    "wind_speed_10m": 10.0,
    "wind_direction_10m": 90.0,
}


def ledger(first, hours, issued="2026-06-10 03:00", offset=0.0, version=3):
    return pd.DataFrame(
        [
            {
                "issued_at_utc": pd.Timestamp(issued),
                "target_timestamp_utc": pd.Timestamp(first) + h * HOUR,
                "metric": metric,
                "forecast_value": value + offset,
                "model_family": "random_forest",
                "model_version": version,
            }
            for h in range(hours)
            for metric, value in VALUES.items()
        ]
    )


def calls(*rows):
    columns = ["timestamp_utc", "agent_name", "status", "alert_signature", "response"]
    return pd.DataFrame(rows, columns=columns)


def drift_rows(*rows):
    columns = ["timestamp_utc", "metric", "drift_type", "score", "threshold", "action_taken"]
    return pd.DataFrame(rows, columns=columns)


def imported_modules(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield (node.module or "").split(".")[0]


def test_dashboard_never_imports_the_pipeline_or_ml_libraries():
    banned = {"src", "torch", "prophet", "shap", "langgraph", "sklearn", "joblib"}
    for path in DASHBOARD.glob("*.py"):
        assert not banned & set(imported_modules(path)), path.name
    assert set(imported_modules(DASHBOARD / "transforms.py")) <= {"math", "numpy", "pandas"}


def test_dashboard_requirements_stay_lightweight():
    lines = (DASHBOARD / "requirements.txt").read_text(encoding="utf-8").split()
    assert "hopsworks[python]>=5.2.0,<5.3.0" in lines
    assert not [r for r in lines if r.startswith(("torch", "prophet", "shap", "langgraph", "scikit-learn"))]


def test_constants_match_the_pipeline_config():
    assert tf.DISPLAY_METRICS == config.DISPLAY_METRICS
    assert tf.CORE_METRICS == config.CORE_METRICS
    assert tf.TARGET_COLS == config.TARGET_COLS
    assert tf.LOCAL_TIMEZONE == config.LOCAL_TIMEZONE
    assert tf.HORIZON_HOURS == config.HORIZON_HOURS
    assert tf.ALERT_REPEAT_HOURS == config.ALERT_REPEAT_HOURS
    assert tf.DATA_DRIFT_THRESHOLD == config.DATA_DRIFT_THRESHOLD
    assert tf.MODEL_DRIFT_THRESHOLD == config.MODEL_DRIFT_THRESHOLD
    assert tf.HAZARD_RULES == config.HAZARD_RULES


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_to_pkt_shifts_by_five_hours(tz):
    out = tf.to_pkt(pd.Series([pd.Timestamp("2026-06-10 20:30", tz=tz)]))
    assert str(out.dt.tz) == "Asia/Karachi"
    assert out.iloc[0].strftime("%Y-%m-%d %H:%M") == "2026-06-11 01:30"


@pytest.mark.parametrize(
    ("degrees", "expected"),
    [(0, "N"), (22.4, "N"), (22.5, "NE"), (90, "E"), (180, "S"), (270, "W"), (359, "N"), (360, "N"), (np.nan, "n/a")],
)
def test_degrees_to_cardinal(degrees, expected):
    assert tf.degrees_to_cardinal(degrees) == expected


@pytest.mark.parametrize(
    ("aqi", "expected"),
    [
        (50, "Good"),
        (50.4, "Good"),
        (51, "Moderate"),
        (101, "Unhealthy for Sensitive Groups"),
        (151, "Unhealthy"),
        (201, "Very Unhealthy"),
        (301, "Hazardous"),
    ],
)
def test_aqi_category(aqi, expected):
    assert tf.aqi_category(aqi) == expected


def test_pivot_keeps_latest_issue_and_next_24_hours():
    older = ledger("2026-06-10 00:00", 30, issued="2026-06-10 01:00", offset=5.0, version=2)
    newer = ledger("2026-06-10 05:00", 2, issued="2026-06-10 03:00")
    wide = tf.pivot_forecast_24h(pd.concat([newer, older]), NOW)
    assert len(wide) == 24
    assert wide["target_timestamp_utc"].iloc[0] == pd.Timestamp("2026-06-10 03:00", tz="UTC")
    assert wide["target_time_pkt"].iloc[0].hour == 8
    by_hour = wide.set_index(wide["target_timestamp_utc"].dt.hour)["us_aqi"]
    assert by_hour.loc[5] == by_hour.loc[6] == 80.0
    assert by_hour.loc[4] == by_hour.loc[7] == 85.0
    assert not tf.is_stale(wide, NOW)


def test_pivot_returns_partial_window_when_fewer_hours_remain():
    wide = tf.pivot_forecast_24h(ledger("2026-06-09 12:00", 20), NOW)
    assert wide["target_timestamp_utc"].tolist() == list(pd.date_range("2026-06-10 03:00", periods=5, freq="h", tz="UTC"))


def test_pivot_falls_back_to_latest_hours_when_stale():
    wide = tf.pivot_forecast_24h(ledger("2026-06-01 00:00", 40), NOW)
    assert len(wide) == 24
    assert wide["target_timestamp_utc"].iloc[-1] == pd.Timestamp("2026-06-02 15:00", tz="UTC")
    assert tf.is_stale(wide, NOW)


@pytest.mark.parametrize("empty", [pd.DataFrame(), ledger("2026-06-10", 0)])
def test_empty_ledger_is_handled(empty):
    wide = tf.pivot_forecast_24h(empty, NOW)
    assert wide.empty
    assert {*VALUES, "target_timestamp_utc", "target_time_pkt"} <= set(wide.columns)
    assert tf.is_stale(wide, NOW)
    assert set(tf.compute_forecast_kpis(wide).values()) == {None}


def test_pivot_adds_missing_metric_columns():
    rows = ledger("2026-06-10 03:00", 3)
    wide = tf.pivot_forecast_24h(rows[rows["metric"] != "uv_index"], NOW)
    assert wide["uv_index"].isna().all()
    kpis = tf.compute_forecast_kpis(wide)
    assert kpis["peak_uv"] is None
    assert kpis["peak_aqi"] == 80.0


def test_kpis_are_exact():
    wide = tf.pivot_forecast_24h(ledger("2026-06-10 03:00", 4), NOW)
    wide["us_aqi"] = [90.0, 160.0, 120.0, 100.0]
    wide["temperature_2m"] = [20.0, 31.0, 28.0, 19.0]
    wide["precipitation_probability"] = [0.0, 40.0, 10.0, 0.0]
    wide["relative_humidity_2m"] = [40.0, 50.0, 60.0, 70.0]
    wide["uv_index"] = [0.0, 7.5, 3.0, 0.0]
    wide["wind_speed_10m"] = [5.0, 6.0, 22.0, 4.0]
    wide["wind_direction_10m"] = [0.0, 90.0, 270.0, 180.0]
    assert tf.compute_forecast_kpis(wide) == {
        "peak_aqi": 160.0,
        "aqi_category": "Unhealthy",
        "temp_min": 19.0,
        "temp_max": 31.0,
        "precip_total": 2.0,
        "precip_prob_max": 40.0,
        "humidity_mean": 55.0,
        "peak_uv": 7.5,
        "peak_wind": 22.0,
        "peak_wind_direction": "W",
    }


def test_hourly_grid_breaks_lines_at_missing_hours():
    wide = tf.pivot_forecast_24h(ledger("2026-06-10 03:00", 6), NOW).drop(index=[2, 3])
    grid = tf.hourly_grid(wide)
    assert len(grid) == 6
    assert grid["us_aqi"].isna().tolist() == [False, False, True, True, False, False]
    assert grid["target_time_pkt"].notna().all()
    assert tf.hourly_grid(wide.iloc[:0]).empty


def test_latest_agent_output_skips_failures_and_other_agents():
    log = calls(
        ("2026-06-10 01:00", "alert", "success", "us_aqi:warning", "old"),
        ("2026-06-10 02:00", "alert", "fallback", "us_aqi:severe", "new"),
        ("2026-06-10 03:00", "alert", "failed", "us_aqi:severe", ""),
        ("2026-06-10 03:00", "weather_report", "success", "", "report"),
    )
    assert tf.get_latest_agent_output(log, "alert")["response"] == "new"
    assert tf.get_latest_agent_output(log, "weather_report")["response"] == "report"
    assert tf.get_latest_agent_output(log, "other") is None
    assert tf.get_latest_agent_output(pd.DataFrame(), "alert") is None


def test_active_alert_expires_after_six_hours():
    log = calls(("2026-06-09 22:00", "alert", "success", "us_aqi:warning", "text"))
    assert tf.active_alert(log, NOW)["response"] == "text"
    assert tf.active_alert(log, NOW + HOUR) is None
    assert tf.active_alert(pd.DataFrame(), NOW) is None


def test_forecast_hazards_match_the_pipeline_rules():
    wide = tf.pivot_forecast_24h(ledger("2026-06-10 03:00", 4), NOW)
    assert tf.forecast_hazards(wide) == []
    wide["us_aqi"] = [90.0, 160.0, 210.0, np.nan]
    wide["relative_humidity_2m"] = [91.0, 50.0, 50.0, 50.0]
    wide["temperature_2m"] = [20.0, 36.0, 41.0, 20.0]
    rows = wide.assign(target_timestamp_utc=wide["target_timestamp_utc"].map(pd.Timestamp.isoformat))
    expected = [(h["label"], h["severity"]) for h in hazards.evaluate_hazards(rows)]
    assert tf.forecast_hazards(wide) == expected
    assert expected == [("Very unhealthy air quality", "severe"), ("Extreme heat", "warning")]
    assert tf.forecast_hazards(wide.iloc[:0]) == []


def test_filter_failed_calls():
    log = calls(
        ("2026-06-10 01:00", "alert", "failed", "", "a"),
        ("2026-06-10 02:00", "alert", "success", "", "b"),
        ("2026-06-10 03:00", "alert", "failed", "", "c"),
    )
    assert tf.filter_failed_calls(log)["response"].tolist() == ["c", "a"]
    assert tf.filter_failed_calls(pd.DataFrame()).empty


def test_filter_drift_events():
    log = drift_rows(
        ("2026-06-10 01:00", "us_aqi", "data_drift", 0.4, 0.25, "retrain_triggered"),
        ("2026-06-10 02:00", "us_aqi", "data_drift", 0.1, 0.25, "none"),
        ("2026-06-10 03:00", "uv_index", "data_drift", 0.3, 0.25, "alert_only_cooldown"),
    )
    assert tf.filter_drift_events(log)["metric"].tolist() == ["uv_index", "us_aqi"]
    assert tf.filter_drift_events(pd.DataFrame()).empty


def test_latest_drift_status_separates_unmeasured_from_healthy():
    log = drift_rows(
        ("2026-06-10 01:00", "us_aqi", "data_drift", 9.0, 0.25, "retrain_triggered"),
        ("2026-06-10 02:00", "us_aqi", "data_drift", 0.4, 0.25, "alert_only_cooldown"),
        ("2026-06-10 02:00", "us_aqi", "model_drift", 0.0, 1.5, "none"),
        ("2026-06-10 02:00", "uv_index", "data_drift", 0.0, 0.25, "none"),
        ("2026-06-10 02:00", "uv_index", "model_drift", 1.8, 1.5, "none"),
    )
    status = tf.latest_drift_status(log).set_index("metric")
    assert status.index.tolist() == tf.CORE_METRICS
    assert status.loc["us_aqi", ["psi", "psi_status"]].tolist() == [0.4, "Breached"]
    assert status.loc["us_aqi", "rmse_status"] == "Not enough realized forecasts yet"
    assert np.isnan(status.loc["us_aqi", "rmse_ratio"])
    assert status.loc["uv_index", ["psi", "psi_status"]].tolist() == [0.0, "Within threshold"]
    assert status.loc["uv_index", "rmse_status"] == "Above threshold, small absolute change"
    assert status.loc["temperature_2m", "psi_status"] == "No data"
    assert tf.latest_drift_status(pd.DataFrame()).empty


def bundle(uv_rmse=0.2):
    score = {"rmse": 0.2, "mae": 0.1, "r2": 0.9}
    families = {
        family: {t: dict(score) for t in tf.TARGET_COLS}
        | {"wind_direction_10m": {"circular_mae": 40.0, "circular_rmse": 60.0}}
        for family in ("naive", "prophet", "random_forest", "lstm")
    }
    families["naive"]["uv_index"]["rmse"] = 0.1
    targets = {t: {"family": "random_forest", "val_rmse": 0.2} for t in tf.TARGET_COLS}
    targets["uv_index"]["val_rmse"] = uv_rmse
    return {"manifest": {"targets": targets}, "metrics_report": {"families": families}}


def test_scorecard_marks_winner_and_retained_models():
    table = tf.scorecard(bundle(uv_rmse=0.15)).set_index("target")
    assert list(table.index) == tf.TARGET_COLS
    assert table.loc["us_aqi", ["active_family", "active_rmse", "origin"]].tolist() == [
        "random_forest",
        0.2,
        "Trained in this version",
    ]
    assert table.loc["uv_index", "origin"] == "Retained from an earlier version"
    assert not table.loc["uv_index", "beats_naive"]
    assert table.loc["us_aqi", "lstm_r2"] == 0.9


def test_scorecard_handles_missing_files():
    assert tf.scorecard({}).empty
    assert tf.scorecard({"manifest": {}, "metrics_report": {}}).empty
