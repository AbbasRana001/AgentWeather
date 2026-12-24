import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.agents import storage
from src.agents.graph import AgentContext, build_graph
from src.config import (
    AGENT_CALL_LOG,
    DISPLAY_METRICS,
    DRIFT_LOG,
    FORECAST_LEDGER,
    LIVE_DAYS,
    MODEL_NAME,
    REFERENCE_DAYS,
    STALE_FEATURE_HOURS,
)
from src.models import dataset
from src.pipelines.run_training import fetch_production

log = logging.getLogger(__name__)


@dataclass
class Bundle:
    targets: dict
    models_dir: Path
    version: int


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.pipelines.run_agents")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force-report", action="store_true")
    parser.add_argument("--local-bundle", type=Path)
    args = parser.parse_args(argv)
    if args.local_bundle and not args.dry_run:
        parser.error("--local-bundle requires --dry-run")
    return args


def load_bundle(project, local_dir=None):
    if local_dir is not None:
        version, bundle_dir = 0, Path(local_dir)
    else:
        model, bundle_dir = fetch_production(project.get_model_registry())
        if model is None:
            raise RuntimeError(f"no registered version of {MODEL_NAME}")
        version = model.version
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    return Bundle(manifest["targets"], bundle_dir / "models", version)


def trailing_window(features):
    since = features["timestamp_utc"].max() - pd.Timedelta(days=LIVE_DAYS + REFERENCE_DAYS)
    return features[features["timestamp_utc"] >= since].reset_index(drop=True)


def print_result(result):
    forecast = pd.DataFrame(result["forecast_24h"])[["target_timestamp_utc", *DISPLAY_METRICS]]
    print(forecast.to_string(index=False, float_format="%.2f"))
    for title, key in (("ALERT", "alert_text"), ("WEATHER REPORT", "weather_report_text")):
        if result.get(key):
            print(f"\n{title}\n{result[key]}")
    drift = pd.DataFrame(result["drift_events"])[["metric", "drift_type", "score", "threshold", "action_taken"]]
    print(f"\nDRIFT\n{drift.to_string(index=False, float_format='%.4f')}")


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    now = pd.Timestamp.now(tz="UTC")
    project = dataset.connect_project()
    fs = project.get_feature_store()
    features = trailing_window(dataset.read_features(project))
    t_now = features["timestamp_utc"].max()
    if now - t_now > pd.Timedelta(hours=STALE_FEATURE_HOURS):
        log.warning("latest feature row is %s; forecasts start from that hour", t_now)

    bundle = load_bundle(project, args.local_bundle)
    context = AgentContext(
        features=features,
        targets=bundle.targets,
        models_dir=bundle.models_dir,
        ledger=storage.safe_read_fg(fs, FORECAST_LEDGER),
        call_log=storage.safe_read_fg(fs, AGENT_CALL_LOG),
        drift_log=storage.safe_read_fg(fs, DRIFT_LOG),
        fs=fs,
    )
    result = build_graph(context).invoke(
        {
            "run_timestamp_utc": now.isoformat(),
            "dry_run": args.dry_run,
            "force_report": args.force_report,
            "model_version": bundle.version,
            "pending_llm_logs": [],
        }
    )
    if result["pending_llm_logs"] and not args.dry_run:
        context.persist(AGENT_CALL_LOG, result["pending_llm_logs"])
    print_result(result)
    if context.failed_writes:
        raise SystemExit(f"failed to write: {', '.join(context.failed_writes)}")


if __name__ == "__main__":
    main()
