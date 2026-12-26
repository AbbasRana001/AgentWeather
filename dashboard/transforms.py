import math

import numpy as np
import pandas as pd

LOCAL_TIMEZONE = "Asia/Karachi"
HORIZON_HOURS = 24
ALERT_REPEAT_HOURS = 6
DATA_DRIFT_THRESHOLD = 0.25
MODEL_DRIFT_THRESHOLD = 1.5

DISPLAY_METRICS = [
    "us_aqi",
    "temperature_2m",
    "precipitation_mm",
    "precipitation_probability",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_10m",
]
CORE_METRICS = [
    "us_aqi",
    "temperature_2m",
    "precipitation_mm",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
]
TARGET_COLS = [
    "us_aqi",
    "temperature_2m",
    "precipitation_mm",
    "precipitation_probability",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_dir_sin",
    "wind_dir_cos",
]
FAMILIES = ["naive", "prophet", "random_forest", "lstm"]
CARDINALS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
AQI_CATEGORIES = [
    (50, "Good"),
    (100, "Moderate"),
    (150, "Unhealthy for Sensitive Groups"),
    (200, "Unhealthy"),
    (300, "Very Unhealthy"),
]
HAZARD_RULES = [
    ("us_aqi", "hazardous", "Hazardous air quality", {"us_aqi": (">=", 300.0)}),
    ("us_aqi", "severe", "Very unhealthy air quality", {"us_aqi": (">=", 200.0)}),
    ("us_aqi", "warning", "Unhealthy air quality", {"us_aqi": (">=", 150.0)}),
    ("temperature_2m", "severe", "Severe heatwave", {"temperature_2m": (">=", 44.0)}),
    ("temperature_2m", "severe", "Hard freeze", {"temperature_2m": ("<=", 0.0)}),
    ("temperature_2m", "warning", "Extreme heat", {"temperature_2m": (">=", 40.0)}),
    ("temperature_2m", "warning", "Freeze", {"temperature_2m": ("<=", 2.0)}),
    ("precipitation_mm", "severe", "Heavy rain and flash flood risk", {"precipitation_mm": (">=", 15.0)}),
    ("precipitation_mm", "warning", "Rain", {"precipitation_mm": (">=", 5.0)}),
    ("precipitation_mm", "warning", "High rain probability", {"precipitation_probability": (">=", 80.0)}),
    (
        "relative_humidity_2m",
        "severe",
        "Extreme heat stress",
        {"relative_humidity_2m": (">=", 90.0), "temperature_2m": (">=", 35.0)},
    ),
    (
        "relative_humidity_2m",
        "warning",
        "High heat stress",
        {"relative_humidity_2m": (">=", 85.0), "temperature_2m": (">=", 32.0)},
    ),
    ("uv_index", "severe", "Extreme UV", {"uv_index": (">=", 11.0)}),
    ("uv_index", "warning", "Very high UV", {"uv_index": (">=", 8.0)}),
    ("wind_speed_10m", "severe", "Severe wind and dust storm risk", {"wind_speed_10m": (">=", 60.0)}),
    ("wind_speed_10m", "warning", "Strong wind", {"wind_speed_10m": (">=", 40.0)}),
]
KPI_KEYS = [
    "peak_aqi",
    "aqi_category",
    "temp_min",
    "temp_max",
    "precip_total",
    "precip_prob_max",
    "humidity_mean",
    "peak_uv",
    "peak_wind",
    "peak_wind_direction",
]


def utc(series):
    return pd.to_datetime(series, utc=True)


def to_pkt(series):
    return utc(series).dt.tz_convert(LOCAL_TIMEZONE)


def degrees_to_cardinal(deg):
    if pd.isna(deg):
        return "n/a"
    return CARDINALS[int(((deg % 360) + 22.5) // 45) % 8]


def aqi_category(aqi):
    return next((name for limit, name in AQI_CATEGORIES if round(aqi) <= limit), "Hazardous")


def _now(now_utc):
    return pd.Timestamp.now(tz="UTC") if now_utc is None else now_utc


def pivot_forecast_24h(ledger_df, now_utc=None):
    if ledger_df.empty:
        stamps = pd.Series(dtype="datetime64[ns, UTC]")
        wide = pd.DataFrame({"target_timestamp_utc": stamps, **{m: pd.Series(dtype=float) for m in DISPLAY_METRICS}})
        return wide.assign(target_time_pkt=to_pkt(stamps))

    rows = ledger_df.assign(
        issued_at_utc=utc(ledger_df["issued_at_utc"]), target_timestamp_utc=utc(ledger_df["target_timestamp_utc"])
    )
    rows = rows.sort_values("issued_at_utc").drop_duplicates(["target_timestamp_utc", "metric"], keep="last")
    wide = rows.pivot(index="target_timestamp_utc", columns="metric", values="forecast_value")
    wide = wide.reindex(columns=DISPLAY_METRICS).rename_axis(columns=None).sort_index()
    upcoming = wide[wide.index >= _now(now_utc).floor("h")]
    wide = (wide.tail(HORIZON_HOURS) if upcoming.empty else upcoming.head(HORIZON_HOURS)).reset_index()
    return wide.assign(target_time_pkt=to_pkt(wide["target_timestamp_utc"]))


def is_stale(wide_df, now_utc=None):
    return wide_df.empty or wide_df["target_timestamp_utc"].max() < _now(now_utc).floor("h")


def hourly_grid(wide_df):
    if wide_df.empty:
        return wide_df
    stamps = wide_df["target_timestamp_utc"]
    hours = pd.date_range(stamps.min(), stamps.max(), freq="h", name="target_timestamp_utc")
    grid = wide_df.set_index("target_timestamp_utc").reindex(hours).reset_index()
    return grid.assign(target_time_pkt=to_pkt(grid["target_timestamp_utc"]))


def _stat(series, how):
    value = getattr(series.dropna(), how)() if series.notna().any() else None
    return None if value is None else float(value)


def compute_forecast_kpis(wide_df):
    kpis = dict.fromkeys(KPI_KEYS)
    kpis.update(
        peak_aqi=_stat(wide_df["us_aqi"], "max"),
        temp_min=_stat(wide_df["temperature_2m"], "min"),
        temp_max=_stat(wide_df["temperature_2m"], "max"),
        precip_total=_stat(wide_df["precipitation_mm"], "sum"),
        precip_prob_max=_stat(wide_df["precipitation_probability"], "max"),
        humidity_mean=_stat(wide_df["relative_humidity_2m"], "mean"),
        peak_uv=_stat(wide_df["uv_index"], "max"),
        peak_wind=_stat(wide_df["wind_speed_10m"], "max"),
    )
    if kpis["peak_aqi"] is not None:
        kpis["aqi_category"] = aqi_category(kpis["peak_aqi"])
    if kpis["peak_wind"] is not None:
        peak_hour = wide_df["wind_speed_10m"].idxmax()
        kpis["peak_wind_direction"] = degrees_to_cardinal(wide_df.loc[peak_hour, "wind_direction_10m"])
    return kpis


def newest_first(df):
    if df.empty:
        return df
    return df.assign(timestamp_utc=utc(df["timestamp_utc"])).sort_values("timestamp_utc", ascending=False)


def get_latest_agent_output(call_log_df, agent_name):
    if call_log_df.empty:
        return None
    rows = call_log_df[
        (call_log_df["agent_name"] == agent_name) & call_log_df["status"].isin(["success", "fallback"])
    ]
    return None if rows.empty else newest_first(rows).iloc[0].to_dict()


def active_alert(call_log_df, now_utc=None):
    latest = get_latest_agent_output(call_log_df, "alert")
    if latest is None or _now(now_utc) - latest["timestamp_utc"] > pd.Timedelta(hours=ALERT_REPEAT_HOURS):
        return None
    return latest


def forecast_hazards(wide_df):
    active = {}
    for metric, severity, label, conditions in HAZARD_RULES:
        matches = pd.Series(True, index=wide_df.index)
        for column, (op, limit) in conditions.items():
            matches &= wide_df[column] >= limit if op == ">=" else wide_df[column] <= limit
        if metric not in active and matches.any():
            active[metric] = (label, severity)
    return list(active.values())


def filter_failed_calls(call_log_df):
    return call_log_df if call_log_df.empty else newest_first(call_log_df[call_log_df["status"] == "failed"])


def filter_drift_events(drift_df):
    return drift_df if drift_df.empty else newest_first(drift_df[drift_df["action_taken"] != "none"])


def measured_drift(drift_df, drift_type):
    if drift_df.empty:
        return drift_df
    rows = drift_df[drift_df["drift_type"] == drift_type]
    if drift_type == "model_drift":
        # the pipeline logs exactly 0.0 until a day of forecasts has matching observations
        rows = rows[rows["score"] > 0]
    return newest_first(rows)


def _psi_status(row):
    return "Breached" if row["score"] > row["threshold"] else "Within threshold"


def _rmse_status(row):
    if row["score"] <= row["threshold"]:
        return "Within threshold"
    return "Above threshold, small absolute change" if row["action_taken"] == "none" else "Breached"


def latest_drift_status(drift_df):
    if drift_df.empty:
        return pd.DataFrame(columns=["metric", "psi", "psi_status", "rmse_ratio", "rmse_status"])
    latest = newest_first(drift_df).drop_duplicates(["metric", "drift_type"]).set_index(["metric", "drift_type"])
    rows = []
    for metric in CORE_METRICS:
        row = {"metric": metric, "psi": np.nan, "psi_status": "No data", "rmse_ratio": np.nan, "rmse_status": "No data"}
        if (metric, "data_drift") in latest.index:
            entry = latest.loc[(metric, "data_drift")]
            row.update(psi=entry["score"], psi_status=_psi_status(entry))
        if (metric, "model_drift") in latest.index:
            entry = latest.loc[(metric, "model_drift")]
            if entry["score"] > 0:
                row.update(rmse_ratio=entry["score"], rmse_status=_rmse_status(entry))
            else:
                row["rmse_status"] = "Not enough realized forecasts yet"
        rows.append(row)
    return pd.DataFrame(rows)


def scorecard(bundle):
    targets = bundle.get("manifest", {}).get("targets")
    families = bundle.get("metrics_report", {}).get("families")
    if not targets or not families:
        return pd.DataFrame()
    rows = []
    for target in TARGET_COLS:
        active = targets[target]
        retained = not math.isclose(active["val_rmse"], families[active["family"]][target]["rmse"], rel_tol=1e-6)
        row = {
            "target": target,
            "active_family": active["family"],
            "active_rmse": active["val_rmse"],
            "origin": "Retained from an earlier version" if retained else "Trained in this version",
            "beats_naive": active["val_rmse"] < families["naive"][target]["rmse"],
        }
        for family in FAMILIES:
            row.update({f"{family}_{name}": families[family][target][name] for name in ("rmse", "mae", "r2")})
        rows.append(row)
    return pd.DataFrame(rows)


def circular_wind_errors(bundle):
    families = bundle.get("metrics_report", {}).get("families", {})
    return pd.DataFrame([{"family": f, **families[f]["wind_direction_10m"]} for f in FAMILIES if f in families])
