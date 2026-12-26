import os

from dotenv import load_dotenv

load_dotenv()

LAT = 31.5204
LON = 74.3587

FEATURE_GROUP_NAME = "lahore_weather_features"
FEATURE_GROUP_VERSION = 1

REQUEST_TIMEOUT = 20
MAX_RETRIES = 3
CHUNK_DAYS = 90
WARMUP_HOURS = 48
HISTORY_DAYS = 7
REPAIR_HOURS = 72
HOURLY_PAST_DAYS = 4

OPEN_METEO_HISTORICAL_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OWM_AIR_URL = "https://api.openweathermap.org/data/2.5/air_pollution/history"
OWM_CURRENT_URL = "https://pro.openweathermap.org/data/2.5/weather"

WEATHER_HOURLY = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "precipitation_probability",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "is_day",
]
AIR_HOURLY = ["us_aqi", "pm2_5", "pm10", "ozone", "uv_index"]

CORE_METRICS = [
    "us_aqi",
    "temperature_2m",
    "precipitation_mm",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
]

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation_mm",
    "precipitation_probability",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "is_day",
]

RAW_COLUMNS = [
    "us_aqi",
    "temperature_2m",
    "precipitation_mm",
    "precipitation_probability",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_10m",
    "pm2_5",
    "pm10",
    "ozone",
    "surface_pressure",
    "cloud_cover",
    "is_day",
]

EXPECTED_COLUMNS = (
    ["timestamp_utc", "source_used", "is_imputed"]
    + ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_day"]
    + [
        "us_aqi",
        "temperature_2m",
        "precipitation_mm",
        "precipitation_probability",
        "relative_humidity_2m",
        "uv_index",
        "wind_speed_10m",
        "wind_direction_10m",
    ]
    + ["wind_dir_sin", "wind_dir_cos"]
    + ["pm2_5", "pm10", "ozone", "surface_pressure", "cloud_cover"]
    + [f"{m}_lag_24h" for m in CORE_METRICS]
    + [f"{m}_diff_3h" for m in CORE_METRICS]
    + [f"{m}_roll_mean_24h" for m in CORE_METRICS]
)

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
_NON_MODEL_COLS = {"timestamp_utc", "source_used", "is_imputed", "wind_direction_10m"}
MODEL_FEATURE_COLS = [c for c in EXPECTED_COLUMNS if c not in _NON_MODEL_COLS]

HORIZON_HOURS = 24
VAL_HOURS = 720
SEQ_LEN = 24
MODEL_NAME = "lahore_weather_models"

FORECAST_LEDGER = "forecast_ledger"
AGENT_CALL_LOG = "agent_call_log"
DRIFT_LOG = "drift_log"

LOCAL_TIMEZONE = "Asia/Karachi"
DAILY_REPORT_HOUR_UTC = 2
ALERT_REPEAT_HOURS = 6
STALE_FEATURE_HOURS = 3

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
METRIC_UNITS = {
    "us_aqi": "",
    "temperature_2m": " C",
    "precipitation_mm": " mm/h",
    "precipitation_probability": "%",
    "relative_humidity_2m": "%",
    "uv_index": "",
    "wind_speed_10m": " km/h",
}

# Ordered most severe first per metric; the first condition column supplies the reported peak.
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

LIVE_DAYS = 7
REFERENCE_DAYS = 30
DATA_DRIFT_THRESHOLD = 0.25
MODEL_DRIFT_THRESHOLD = 1.5
MIN_REALIZED_HOURS = 24
RETRAIN_COOLDOWN_HOURS = 24
MIN_ABS_RMSE_DELTA = {
    "us_aqi": 15.0,
    "temperature_2m": 1.5,
    "precipitation_mm": 0.5,
    "relative_humidity_2m": 5.0,
    "uv_index": 0.8,
    "wind_speed_10m": 3.0,
}
GITHUB_API_VERSION = "2022-11-28"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
GROQ_TIMEOUT = 15
GROQ_TEMPERATURE = 0.3
GROQ_MAX_TOKENS = 1200
MAX_LOG_CHARS = 8000


def openweather_key():
    return os.environ["OPENWEATHER_API_KEY"]
