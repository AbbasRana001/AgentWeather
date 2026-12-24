import pandas as pd

from src.config import AGENT_CALL_LOG, DRIFT_LOG, FORECAST_LEDGER

SCHEMAS = {
    FORECAST_LEDGER: {
        "primary_key": ["issued_at_utc", "target_timestamp_utc", "metric"],
        "event_time": "issued_at_utc",
        "description": "Hourly 24-hour-ahead forecasts for Lahore, one row per target hour and metric.",
        "columns": {
            "issued_at_utc": "timestamp",
            "target_timestamp_utc": "timestamp",
            "metric": "string",
            "forecast_value": "float64",
            "model_family": "string",
            "model_version": "int32",
        },
    },
    AGENT_CALL_LOG: {
        "primary_key": ["call_id"],
        "event_time": "timestamp_utc",
        "description": "Prompt, response, latency, and status of every agent text generation attempt.",
        "columns": {
            "call_id": "string",
            "timestamp_utc": "timestamp",
            "agent_name": "string",
            "model_name": "string",
            "alert_signature": "string",
            "prompt": "string",
            "response": "string",
            "latency_ms": "float64",
            "status": "string",
            "error_message": "string",
        },
    },
    DRIFT_LOG: {
        "primary_key": ["event_id"],
        "event_time": "timestamp_utc",
        "description": "Hourly data and model drift scores with the action taken.",
        "columns": {
            "event_id": "string",
            "timestamp_utc": "timestamp",
            "metric": "string",
            "drift_type": "string",
            "score": "float64",
            "threshold": "float64",
            "action_taken": "string",
        },
    },
}
NO_ROWS_MESSAGES = ("No data found", "No commits found", "No delta logs found", "No hudi properties found")


def cast_rows(name, rows):
    columns = SCHEMAS[name]["columns"]
    frame = pd.DataFrame(rows, columns=list(columns))
    for column, kind in columns.items():
        if kind == "timestamp":
            frame[column] = pd.to_datetime(frame[column], utc=True)
        elif kind == "string":
            frame[column] = frame[column].fillna("").astype(str)
        else:
            frame[column] = frame[column].astype(kind)
    return frame


def _has_no_rows(exc):
    while exc is not None:
        if any(message in str(exc) for message in NO_ROWS_MESSAGES):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def safe_read_fg(fs, name, version=1):
    feature_group = fs.get_feature_group(name, version=version)
    if feature_group is None:
        return cast_rows(name, [])
    try:
        frame = feature_group.read()
    except Exception as exc:
        # an outage must not look like an empty table: that would repeat alerts and bypass the retrain cooldown
        if not _has_no_rows(exc):
            raise
        return cast_rows(name, [])
    return cast_rows(name, frame)


def insert_rows(fs, name, rows, version=1):
    schema = SCHEMAS[name]
    feature_group = fs.get_or_create_feature_group(
        name=name,
        version=version,
        primary_key=schema["primary_key"],
        event_time=schema["event_time"],
        online_enabled=False,
        description=schema["description"],
    )
    feature_group.insert(cast_rows(name, rows), write_options={"wait_for_job": True})
