import pandas as pd

from src.config import ALERT_REPEAT_HOURS, HAZARD_RULES, LOCAL_TIMEZONE

SEVERITY_RANK = {"warning": 1, "severe": 2, "hazardous": 3}
COMPARE = {">=": pd.Series.ge, "<=": pd.Series.le}


def _matches(frame, conditions):
    mask = pd.Series(True, index=frame.index)
    for column, (op, threshold) in conditions.items():
        mask &= COMPARE[op](frame[column], threshold)
    return frame[mask]


def _hazard(metric, severity, label, conditions, hits):
    column, (op, _) = next(iter(conditions.items()))
    peak = hits.loc[hits[column].idxmax() if op == ">=" else hits[column].idxmin()]
    stamp = pd.Timestamp(peak["target_timestamp_utc"])
    return {
        "metric": metric,
        "severity": severity,
        "label": label,
        "peak_variable": column,
        "peak_value": float(peak[column]),
        "peak_time_utc": stamp.isoformat(),
        "peak_time_pkt": stamp.tz_convert(LOCAL_TIMEZONE).isoformat(),
    }


def evaluate_hazards(forecast):
    frame = pd.DataFrame(forecast)
    active = {}
    for metric, severity, label, conditions in HAZARD_RULES:
        if metric in active:
            continue
        hits = _matches(frame, conditions)
        if not hits.empty:
            active[metric] = _hazard(metric, severity, label, conditions, hits)
    return list(active.values())


def alert_signature(active_hazards):
    return ";".join(sorted(f"{h['metric']}:{h['severity']}" for h in active_hazards))


def _recent_severities(call_log, now):
    sent = call_log[
        (call_log["agent_name"] == "alert")
        & call_log["status"].isin(["success", "fallback"])
        & (call_log["timestamp_utc"] > now - pd.Timedelta(hours=ALERT_REPEAT_HOURS))
    ]
    highest = {}
    for signature in sent["alert_signature"]:
        for pair in filter(None, signature.split(";")):
            metric, severity = pair.split(":")
            highest[metric] = max(highest.get(metric, 0), SEVERITY_RANK[severity])
    return highest


def should_trigger_alert(active_hazards, call_log, now):
    recent = _recent_severities(call_log, now)
    return any(SEVERITY_RANK[h["severity"]] > recent.get(h["metric"], 0) for h in active_hazards)
