import logging
import os
import uuid

import numpy as np
import pandas as pd
import requests

from src.config import (
    CORE_METRICS,
    DATA_DRIFT_THRESHOLD,
    GITHUB_API_VERSION,
    LIVE_DAYS,
    MIN_ABS_RMSE_DELTA,
    MIN_REALIZED_HOURS,
    MODEL_DRIFT_THRESHOLD,
    REFERENCE_DAYS,
    REQUEST_TIMEOUT,
    RETRAIN_COOLDOWN_HOURS,
)

log = logging.getLogger(__name__)


def psi(ref, live):
    ref, live = np.asarray(ref, dtype=float), np.asarray(live, dtype=float)
    if not len(ref) or not len(live):
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    if len(edges) < 2:
        return 0.0 if live.mean() <= 0.5 else 0.30
    live_floor = ref_floor = 1e-4
    if len(edges) == 2:
        # over 90% of ref sits at one value (dry-season rain), so compare "at the minimum" with "above it";
        # the half-count floor keeps an ordinary dry week from scoring as drift
        edges = np.array([edges[0], np.nextafter(edges[0], np.inf), edges[1]])
        live_floor, ref_floor = 0.5 / len(live), 0.5 / len(ref)
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.clip(np.histogram(live, bins=edges)[0] / len(live), live_floor, 1.0)
    q = np.clip(np.histogram(ref, bins=edges)[0] / len(ref), ref_floor, 1.0)
    return float(np.sum((p - q) * np.log(p / q)))


def data_drift_scores(features):
    stamps = features["timestamp_utc"]
    t_now = stamps.max()
    split = t_now - pd.Timedelta(days=LIVE_DAYS)
    live = features[stamps >= split]
    ref = features[(stamps >= split - pd.Timedelta(days=REFERENCE_DAYS)) & (stamps <= split)]
    return {metric: psi(ref[metric], live[metric]) for metric in CORE_METRICS}


def realized_rmse(features, ledger, metric, model_version):
    t_now = features["timestamp_utc"].max()
    since = t_now - pd.Timedelta(days=LIVE_DAYS)
    # forecasts from a replaced model would keep breaching for days after a successful retrain
    issued = ledger[
        (ledger["metric"] == metric)
        & (ledger["model_version"] == model_version)
        & ledger["target_timestamp_utc"].between(since, t_now)
    ]
    issued = issued.sort_values("issued_at_utc").drop_duplicates("target_timestamp_utc", keep="last")
    joined = issued.merge(
        features[["timestamp_utc", metric]], left_on="target_timestamp_utc", right_on="timestamp_utc", how="inner"
    )
    if len(joined) < MIN_REALIZED_HOURS:
        return None
    return float(np.sqrt(((joined["forecast_value"] - joined[metric]) ** 2).mean()))


def model_drift_score(recent_rmse, val_rmse, metric):
    if recent_rmse is None:
        return 0.0, False
    ratio = recent_rmse / max(val_rmse, 1e-6)
    return ratio, ratio > MODEL_DRIFT_THRESHOLD and recent_rmse - val_rmse > MIN_ABS_RMSE_DELTA[metric]


def in_cooldown(drift_log, now):
    since = now - pd.Timedelta(hours=RETRAIN_COOLDOWN_HOURS)
    return bool(((drift_log["action_taken"] == "retrain_triggered") & (drift_log["timestamp_utc"] >= since)).any())


def dispatch_retrain():
    repository, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GH_WORKFLOW_TOKEN", "").strip()
    if not repository or not token:
        log.warning("retrain not dispatched: GITHUB_REPOSITORY or GH_WORKFLOW_TOKEN is unset")
        return False
    try:
        response = requests.post(
            f"https://api.github.com/repos/{repository}/actions/workflows/train.yml/dispatches",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
            },
            json={"ref": "main", "inputs": {"trigger_reason": "drift_detected"}},
            timeout=REQUEST_TIMEOUT,
        )
    except (requests.RequestException, ValueError) as exc:
        log.warning("retrain dispatch failed: %s", type(exc).__name__)
        return False
    if response.status_code not in (200, 204):
        log.warning("retrain dispatch failed: HTTP %d", response.status_code)
        return False
    return True


def _breach_action(drift_log, now, dry_run):
    if in_cooldown(drift_log, now):
        return "alert_only_cooldown"
    if dry_run:
        return "dry_run"
    return "retrain_triggered" if dispatch_retrain() else "retrain_trigger_failed"


def evaluate_drift(features, ledger, drift_log, targets, model_version, now, dry_run):
    checks = [
        (metric, "data_drift", score, DATA_DRIFT_THRESHOLD, score > DATA_DRIFT_THRESHOLD)
        for metric, score in data_drift_scores(features).items()
    ]
    for metric in CORE_METRICS:
        recent = realized_rmse(features, ledger, metric, model_version)
        ratio, breached = model_drift_score(recent, targets[metric]["val_rmse"], metric)
        checks.append((metric, "model_drift", ratio, MODEL_DRIFT_THRESHOLD, breached))

    action = _breach_action(drift_log, now, dry_run) if any(c[-1] for c in checks) else "none"
    events = [
        {
            "event_id": str(uuid.uuid4()),
            "timestamp_utc": now.isoformat(),
            "metric": metric,
            "drift_type": drift_type,
            "score": score,
            "threshold": threshold,
            "action_taken": action if breached else "none",
        }
        for metric, drift_type, score, threshold, breached in checks
    ]
    return events, action == "retrain_triggered"
