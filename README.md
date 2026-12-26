# AgentWeather

**Live dashboard:** https://agentweather-lhr.streamlit.app/

24-hour weather and air quality forecasts for Lahore, Pakistan, with automated alerts, daily written reports, and drift monitoring. Results and known issues are in [REPORT.md](REPORT.md).

On the initial Oct-Nov 2026 holdout (v1/v2), Random Forest cut 24-hour AQI RMSE by 21.6% over a naive persistence baseline (25.05 vs. 31.95). On the Dec 2026 winter-smog retrain (v3, AQI PSI 2.17), 7 of 9 targets still beat the naive baseline (up to 25.1% RMSE reduction on precipitation), while AQI degraded to 36.34 vs. 35.26 naive; the full v3 tables are in [REPORT.md](REPORT.md).

## What it does

- Combines Open-Meteo and OpenWeather data into one hourly feature table covering two years.
- Forecasts air quality, temperature, precipitation, rain probability, humidity, UV, and wind 24 hours ahead. Prophet, Random Forest, and an LSTM are trained for each target, and the one with the lowest validation RMSE is used.
- Runs a LangGraph workflow that issues forecasts, raises hazard alerts, writes a daily weather report, and starts retraining when it detects drift.
- Stores features, forecasts, logs, and models in Hopsworks, and runs on GitHub Actions.
- Shows the results on a Streamlit dashboard in Pakistan time (PKT).

## Architecture

```mermaid
flowchart LR
    OM[Open-Meteo] --> ING[Ingestion and features]
    OWM[OpenWeather] --> ING
    ING --> FS[(Hopsworks feature store)]
    FS --> TR[Training and SHAP]
    TR --> MR[(Hopsworks model registry)]
    FS --> AG[LangGraph agents]
    MR --> AG
    GQ[Groq LLM] --> AG
    AG --> LOG[(Forecast ledger, agent log, drift log)]
    AG -- drift detected --> TR
    LOG --> UI[Streamlit dashboard]
    MR --> UI
```

| Path | Purpose |
| :--- | :--- |
| `src/pipelines/` | Entry points for ingestion, EDA, training, and agents |
| `src/models/` | Dataset preparation, model families, SHAP |
| `src/agents/` | Agent graph, hazard rules, drift checks, LLM client, storage |
| `dashboard/` | Streamlit app |
| `.github/workflows/` | Hourly pipeline, daily training, CI |

## Setup

Requires Python 3.12 on Linux, macOS, or WSL.

```bash
git clone https://github.com/AbbasRana001/AgentWeather.git
cd AgentWeather
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

| Variable | Used for |
| :--- | :--- |
| `OPENWEATHER_API_KEY` | Particulate history and fallback weather |
| `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` | Feature store and model registry |
| `GROQ_API_KEY` | Alert and report text; a template is used if it is missing |
| `GITHUB_REPOSITORY`, `GH_WORKFLOW_TOKEN` | Starting a retraining run when drift is detected |

## Running the pipeline

```bash
python -m src.pipelines.run_ingestion --mode backfill --days 730
python -m src.pipelines.run_eda
python -m src.pipelines.run_training
python -m src.pipelines.run_ingestion --mode hourly
python -m src.pipelines.run_agents --force-report
```

Ingestion, training, and agents accept `--dry-run`, which skips every write to Hopsworks.

In GitHub Actions, add the variables above as repository secrets, except `GITHUB_REPOSITORY`, which Actions provides. The hourly pipeline is scheduled at minute 5 and training at 00:20 UTC.

## Running the dashboard

The dashboard only reads from Hopsworks and has its own dependencies, so use a separate environment:

```bash
python3.12 -m venv .venv-dashboard && source .venv-dashboard/bin/activate
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

To deploy on Streamlit Community Cloud, create an app from the `main` branch with `dashboard/app.py` as the main file. In the advanced settings, choose Python 3.12 and add two secrets:

```toml
HOPSWORKS_API_KEY = "..."
HOPSWORKS_PROJECT = "..."
```

## Tests

```bash
pip install ruff==0.17.6
pytest -q
ruff check src tests dashboard
```

The tests run offline and need no credentials.
