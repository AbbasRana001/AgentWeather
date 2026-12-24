import logging
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.agents import drift, hazards, storage
from src.agents.llm import call_llm_with_logging
from src.config import (
    DAILY_REPORT_HOUR_UTC,
    DISPLAY_METRICS,
    DRIFT_LOG,
    FORECAST_LEDGER,
    HORIZON_HOURS,
    LOCAL_TIMEZONE,
    METRIC_UNITS,
)
from src.models.dataset import clip_predictions, lstm_sequences
from src.pipelines.fetch_and_engineer import reconstruct_wind_direction
from src.pipelines.run_training import predict_bundle

log = logging.getLogger(__name__)

CARDINALS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
STYLE = "Use plain English and Lahore local time (PKT). Do not use Markdown, emojis, or any figure not given below."


class AgentState(TypedDict):
    run_timestamp_utc: str
    dry_run: bool
    force_report: bool
    model_version: int
    forecast_24h: list[dict]
    active_hazards: list[dict]
    alert_signature: str
    new_alert_triggered: bool
    alert_text: str
    weather_report_text: str
    drift_events: list[dict]
    retrain_triggered: bool
    pending_llm_logs: Annotated[list[dict], operator.add]


@dataclass
class AgentContext:
    features: pd.DataFrame
    targets: dict
    models_dir: Path
    ledger: pd.DataFrame
    call_log: pd.DataFrame
    drift_log: pd.DataFrame
    fs: Any
    failed_writes: list[str] = field(default_factory=list)

    def persist(self, name, rows):
        try:
            storage.insert_rows(self.fs, name, rows)
        except Exception:
            log.exception("could not write %d rows to %s", len(rows), name)
            self.failed_writes.append(name)


def _inference_rows(features, targets):
    t_now = features["timestamp_utc"].max()
    expected = pd.date_range(end=t_now, periods=HORIZON_HOURS, freq="h")
    rows = features[features["timestamp_utc"].isin(expected)]
    if any(entry["family"] == "lstm" for entry in targets.values()):
        _, complete = lstm_sequences(features, rows["timestamp_utc"])
        rows = rows[rows["timestamp_utc"].isin(complete)]
    missing = expected.difference(pd.DatetimeIndex(rows["timestamp_utc"]))
    if len(missing):
        hours = ", ".join(stamp.strftime("%Y-%m-%dT%H:%M") for stamp in missing)
        log.warning("no forecast from %d feature hours without usable rows (UTC): %s", len(missing), hours)
    if rows.empty:
        raise ValueError(f"no usable feature rows in the {HORIZON_HOURS}h ending {t_now}")
    return rows.reset_index(drop=True)


def compute_forecast(features, targets, models_dir):
    rows = _inference_rows(features, targets)
    preds = clip_predictions(predict_bundle(models_dir, targets, features, rows), rows["is_day"].to_numpy())
    preds["wind_direction_10m"] = reconstruct_wind_direction(preds["wind_dir_sin"], preds["wind_dir_cos"])
    stamps = rows["timestamp_utc"] + pd.Timedelta(hours=HORIZON_HOURS)
    return [
        {"target_timestamp_utc": stamp.isoformat(), **values}
        for stamp, values in zip(stamps, preds[DISPLAY_METRICS].astype(float).to_dict("records"), strict=True)
    ]


def remaining_hours(forecast, now):
    return [row for row in forecast if pd.Timestamp(row["target_timestamp_utc"]) >= now.floor("h")]


def _model_family(targets, metric):
    if metric != "wind_direction_10m":
        return targets[metric]["family"]
    sin_family, cos_family = targets["wind_dir_sin"]["family"], targets["wind_dir_cos"]["family"]
    return sin_family if sin_family == cos_family else f"{sin_family}+{cos_family}"


def ledger_rows(forecast, targets, model_version, issued_at, ledger):
    present = set(ledger["target_timestamp_utc"])
    return [
        {
            "issued_at_utc": issued_at,
            "target_timestamp_utc": row["target_timestamp_utc"],
            "metric": metric,
            "forecast_value": row[metric],
            "model_family": _model_family(targets, metric),
            "model_version": model_version,
        }
        for row in forecast
        if pd.Timestamp(row["target_timestamp_utc"]) not in present
        for metric in DISPLAY_METRICS
    ]


def _clock(stamp):
    return pd.Timestamp(stamp).tz_convert(LOCAL_TIMEZONE).strftime("%a %H:%M PKT")


def summarize_forecast(forecast):
    frame = pd.DataFrame(forecast)
    lines = [f"Period: {_clock(forecast[0]['target_timestamp_utc'])} to {_clock(forecast[-1]['target_timestamp_utc'])}"]
    for metric, name in (
        ("temperature_2m", "Temperature"),
        ("us_aqi", "US AQI"),
        ("uv_index", "UV index"),
        ("relative_humidity_2m", "Relative humidity"),
        ("wind_speed_10m", "Wind speed"),
    ):
        peak = frame.loc[frame[metric].idxmax()]
        unit = METRIC_UNITS[metric]
        lines.append(
            f"{name}: low {frame[metric].min():.1f}{unit}, high {peak[metric]:.1f}{unit}"
            f" at {_clock(peak['target_timestamp_utc'])}"
        )
    sectors = ((frame["wind_direction_10m"] + 22.5) // 45 % 8).astype(int)
    lines.append(f"Dominant wind direction: from the {CARDINALS[sectors.mode().iloc[0]]}")
    lines.append(
        f"Rain: {frame['precipitation_mm'].sum():.1f} mm total,"
        f" {frame['precipitation_probability'].max():.0f}% maximum hourly probability"
    )
    if len(frame) < HORIZON_HOURS:
        lines.append(f"Coverage: {len(frame)} of {HORIZON_HOURS} hours available")
    return "\n".join(lines)


def describe_hazards(active_hazards):
    return "\n".join(
        f"{h['label']} ({h['severity']}): peak {h['peak_value']:.1f}{METRIC_UNITS[h['peak_variable']]}"
        f" at {_clock(h['peak_time_utc'])}"
        for h in active_hazards
    )


def alert_template(active_hazards):
    return (
        f"Weather alert for Lahore\n{describe_hazards(active_hazards)}\n\n"
        "General Public: Limit exposure around the peak hours listed above and follow local advisories.\n"
        "Sensitive Groups: Children, older adults, and people with heart or lung conditions should stay indoors"
        " during the peak hours.\n"
        "Outdoor Workers: Move heavy work away from the peak hours, take regular breaks, and use suitable protection."
    )


def report_template(forecast, active_hazards):
    hazards_text = describe_hazards(active_hazards) or "No hazard thresholds are expected to be crossed."
    return f"Lahore weather report\n\n{summarize_forecast(forecast)}\n\n{hazards_text}"


def alert_prompt(active_hazards):
    return (
        "Write a concise hazard alert for Lahore, Pakistan with exactly three sections titled"
        f" General Public, Sensitive Groups, and Outdoor Workers. {STYLE}\n\n"
        f"Forecast hazards for the next 24 hours:\n{describe_hazards(active_hazards)}"
    )


def report_prompt(forecast, active_hazards):
    return (
        "Write one concise news-style weather report for Lahore, Pakistan in 3 to 4 short paragraphs."
        f" {STYLE}\n\nForecast for the next 24 hours:\n{summarize_forecast(forecast)}\n\n"
        f"Active hazards:\n{describe_hazards(active_hazards) or 'None'}"
    )


def daily_report_due(now, call_log):
    due_from = now.normalize() + pd.Timedelta(hours=DAILY_REPORT_HOUR_UTC)
    if now < due_from:
        return False
    written = call_log[
        (call_log["agent_name"] == "weather_report")
        & call_log["status"].isin(["success", "fallback"])
        & (call_log["timestamp_utc"] >= due_from)
    ]
    return written.empty


def build_graph(context):
    def forecast_node(state):
        forecast = compute_forecast(context.features, context.targets, context.models_dir)
        if not state["dry_run"]:
            issued_at = context.features["timestamp_utc"].max()
            rows = ledger_rows(forecast, context.targets, state["model_version"], issued_at, context.ledger)
            if rows:
                context.persist(FORECAST_LEDGER, rows)
        return {"forecast_24h": forecast}

    def alert_node(state):
        now = pd.Timestamp(state["run_timestamp_utc"])
        upcoming = remaining_hours(state["forecast_24h"], now)
        active = hazards.evaluate_hazards(upcoming) if upcoming else []
        signature = hazards.alert_signature(active)
        triggered = hazards.should_trigger_alert(active, context.call_log, now)
        text, logs = "", []
        if triggered:
            text, logs = call_llm_with_logging(
                "alert", alert_prompt(active), lambda: alert_template(active), alert_signature=signature
            )
        return {
            "active_hazards": active,
            "alert_signature": signature,
            "new_alert_triggered": triggered,
            "alert_text": text,
            "pending_llm_logs": logs,
        }

    def weather_report_node(state):
        forecast = remaining_hours(state["forecast_24h"], pd.Timestamp(state["run_timestamp_utc"]))
        active = state["active_hazards"]
        text, logs = call_llm_with_logging(
            "weather_report",
            report_prompt(forecast, active),
            lambda: report_template(forecast, active),
            alert_signature=state["alert_signature"],
        )
        return {"weather_report_text": text, "pending_llm_logs": logs}

    def drift_node(state):
        events, retrain = drift.evaluate_drift(
            context.features,
            context.ledger,
            context.drift_log,
            context.targets,
            state["model_version"],
            pd.Timestamp(state["run_timestamp_utc"]),
            state["dry_run"],
        )
        if not state["dry_run"]:
            context.persist(DRIFT_LOG, events)
        return {"drift_events": events, "retrain_triggered": retrain}

    def route_after_alert(state):
        now = pd.Timestamp(state["run_timestamp_utc"])
        if not remaining_hours(state["forecast_24h"], now):
            log.warning("no forecast hours remain after %s; skipping alert and weather report", now)
            return "drift_node"
        if daily_report_due(now, context.call_log) or state["new_alert_triggered"] or state["force_report"]:
            return "weather_report_node"
        return "drift_node"

    builder = StateGraph(AgentState)
    for node in (forecast_node, alert_node, weather_report_node, drift_node):
        builder.add_node(node.__name__, node)
    builder.add_edge(START, "forecast_node")
    builder.add_edge("forecast_node", "alert_node")
    builder.add_conditional_edges("alert_node", route_after_alert, ["weather_report_node", "drift_node"])
    builder.add_edge("weather_report_node", "drift_node")
    builder.add_edge("drift_node", END)
    return builder.compile()
