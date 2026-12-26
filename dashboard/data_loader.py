import json
import logging
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

CACHE_TTL = 900
READ_TIMEOUT = 60
MODEL_NAME = "lahore_weather_models"
BUNDLE_FILES = ("manifest", "metrics_report", "shap_summary", "eda_summary")
NO_ROWS_MESSAGES = ("No data found", "No commits found", "No delta logs found", "No hudi properties found")
CREDENTIALS = ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT")


def _setting(name):
    try:
        value = st.secrets.get(name)
    except FileNotFoundError:
        value = None
    return str(value or os.environ.get(name, "")).strip()


def missing_credentials():
    return [name for name in CREDENTIALS if not _setting(name)]


def _has_no_rows(exc):
    while exc is not None:
        if any(message in str(exc) for message in NO_ROWS_MESSAGES):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


@st.cache_resource(show_spinner=False)
def _project():
    import hopsworks

    return hopsworks.login(api_key_value=_setting("HOPSWORKS_API_KEY"), project=_setting("HOPSWORKS_PROJECT"))


@st.cache_data(ttl=CACHE_TTL, show_spinner="Loading data from Hopsworks")
def _read_table(name):
    feature_group = _project().get_feature_store().get_feature_group(name, version=1)
    if feature_group is None:
        return pd.DataFrame()
    try:
        return feature_group.read(read_options={"arrow_flight_config": {"timeout": READ_TIMEOUT}})
    except Exception as exc:
        if _has_no_rows(exc):
            return pd.DataFrame()
        raise


@st.cache_data(ttl=CACHE_TTL, show_spinner="Loading model metadata from Hopsworks")
def _read_bundle_metadata():
    project = _project()
    models = project.get_model_registry().get_models(MODEL_NAME)
    if not models:
        return {}
    model = max(models, key=lambda m: m.version)
    dataset_api = project.get_dataset_api()
    bundle = {"version": model.version}
    # model.download() would also pull every model binary
    with tempfile.TemporaryDirectory() as scratch:
        for name in BUNDLE_FILES:
            remote = f"{model.model_files_path}/{name}.json"
            if not dataset_api.exists(remote):
                bundle[name] = {}
                continue
            dataset_api.download(remote, scratch, overwrite=True)
            bundle[name] = json.loads((Path(scratch) / f"{name}.json").read_text(encoding="utf-8"))
    return bundle


def _guarded(label, read, empty, errors):
    try:
        return read()
    except Exception:
        # caught outside the cached function so that an outage is retried instead of cached
        log.exception("could not load %s", label)
        _project.clear()
        errors.append(label)
        return empty


def load_forecast_ledger(errors):
    return _guarded("forecast_ledger", lambda: _read_table("forecast_ledger"), pd.DataFrame(), errors)


def load_agent_call_log(errors):
    return _guarded("agent_call_log", lambda: _read_table("agent_call_log"), pd.DataFrame(), errors)


def load_drift_log(errors):
    return _guarded("drift_log", lambda: _read_table("drift_log"), pd.DataFrame(), errors)


def load_model_bundle_metadata(errors):
    return _guarded("model metadata", _read_bundle_metadata, {}, errors)
