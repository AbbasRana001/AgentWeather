# AgentWeather: Technical Report

All live figures come from one snapshot of the Hopsworks tables and model bundle v3, taken on 2026-12-26 at 08:55 UTC. The system had only just gone live, so the agent and drift results rest on very few runs. Each section says where that matters.

## 1. Data sources and fusion

| Source | Used for |
| :--- | :--- |
| Open-Meteo Historical Forecast | Two-year weather backfill |
| Open-Meteo Forecast | Hourly weather updates |
| Open-Meteo Air Quality | US AQI, PM2.5, PM10, ozone, UV index |
| OpenWeather Air Pollution | Second reading of PM2.5 and PM10 |
| OpenWeather Current Weather | Fallback when Open-Meteo has no weather for the current hour |

Every source is aligned to the UTC hour. PM2.5 and PM10 are the average of both providers when both respond. The `source_used` column records what each row was built from:

| `source_used` | Rows | Share |
| :--- | ---: | ---: |
| `fused` | 16,572 | 90.9% |
| `open_meteo_only` | 1,656 | 9.1% |
| `owm_fallback` | 0 | 0.0% |

The training data for v3 has 18,228 hourly rows from 2024-11-25 00:00 to 2026-12-26 07:00 UTC. That period contains 18,272 hours, so 44 were missing (see section 4).

Lahore's air quality dominates the data. The mean US AQI is 157.8 and the maximum is 542. AQI exceeded 150 in 10,699 hours (58.7%) and 300 in 194 hours. The monthly mean ranges from 110.0 in April to 220.1 in January. Temperature exceeded 40 °C in 281 hours, and wind never exceeded 40 km/h.

## 2. Causal imputation

Gaps are filled using past values only, so no future information reaches training. The steps run in order until the gap is filled:

1. `is_day` takes the value from 24 hours earlier, because sunrise and sunset move by only about a minute a day.
2. Other columns carry the last value forward for up to 3 hours, then use the value from 24 hours earlier.
3. Longer gaps use the median of the previous 7 values at the same hour. Wind direction uses a circular mean, because an ordinary average of 355 and 5 degrees points the wrong way.

The `is_imputed` flag is set on 0.37% of rows.

## 3. Models, validation, and explainability

### Why these models

- **Naive baseline:** tomorrow equals today at the same hour. Any useful model has to beat it.
- **Prophet:** models daily, weekly, and yearly cycles directly.
- **Random Forest:** handles non-linear interactions between features and supports exact tree-based SHAP values.
- **LSTM (PyTorch):** reads the last 24 hours as a sequence and predicts all nine targets together.

### Validation

The last 720 hours are held out, with a 24-hour gap before them so that no training target falls inside the validation period. For v3 that window runs from 2026-11-23 11:00 to 2026-12-23 10:00 UTC and has 712 usable rows. For each target, the family with the lowest RMSE becomes the candidate, and it replaces the production model only if it scores better on the same window.

### Results for bundle v3

Each cell shows RMSE / MAE / R². Bold marks the family in production.

| Target | Naive | Prophet | Random Forest | LSTM |
| :--- | :--- | :--- | :--- | :--- |
| `us_aqi` | 35.258 / 26.469 / 0.571 | 59.239 / 44.920 / -0.212 | 46.756 / 35.187 / 0.245 | **36.338 / 26.682 / 0.544** |
| `temperature_2m` | 1.257 / 0.900 / 0.879 | 4.212 / 3.544 / -0.356 | **1.201 / 0.866 / 0.890** | 1.619 / 1.251 / 0.800 |
| `precipitation_mm` | 0.193 / 0.045 / -0.808 | 0.151 / 0.057 / -0.108 | 0.155 / 0.051 / -0.169 | **0.144 / 0.037 / -0.014** |
| `precipitation_probability` | 19.055 / 7.803 / -0.330 | 16.986 / 7.412 / -0.057 | **15.749 / 8.186 / 0.092** | 17.426 / 6.225 / -0.112 |
| `relative_humidity_2m` | 8.025 / 5.381 / 0.668 | 11.969 / 9.091 / 0.261 | **7.814 / 5.319 / 0.685** | 9.584 / 6.467 / 0.526 |
| `uv_index` | 0.311 / 0.102 / 0.867 | 0.871 / 0.422 / -0.043 | **0.314 / 0.108 / 0.864** | 0.384 / 0.166 / 0.797 |
| `wind_speed_10m` | 2.412 / 1.907 / -0.342 | **2.086 / 1.714 / -0.004** | 2.094 / 1.694 / -0.011 | 2.246 / 1.782 / -0.164 |
| `wind_dir_sin` | 0.919 / 0.714 / -0.592 | 0.754 / 0.660 / -0.071 | **0.716 / 0.586 / 0.035** | 0.854 / 0.648 / -0.373 |
| `wind_dir_cos` | 0.681 / 0.501 / -0.410 | 0.576 / 0.493 / -0.007 | **0.557 / 0.457 / 0.059** | 0.570 / 0.441 / 0.013 |

For `uv_index`, production kept the Random Forest from an earlier version because it scored slightly better (RMSE 0.3140) than the newly trained one (0.3144).

| Wind direction, degrees | Naive | Prophet | Random Forest | LSTM |
| :--- | ---: | ---: | ---: | ---: |
| Circular MAE | 64.5 | 65.7 | 59.4 | 58.2 |
| Circular RMSE | 81.2 | 81.8 | 76.2 | 75.2 |

What the numbers show:

- **Seven of nine targets beat the baseline.** The largest RMSE gains are precipitation (25.1%), `wind_dir_sin` (22.2%), and `wind_dir_cos` (18.3%).
- **AQI and UV do not.** The production AQI model is 3.1% worse than the naive baseline, and UV is about 0.8% worse. The promotion rule compares models with each other and with production, but not with the baseline. Adding that check is the most useful next step.
- **Temperature and humidity gains are small** (4.5% and 2.6%), because the same hour yesterday is already a strong predictor.
- **Precipitation, wind speed, and wind direction are still hard to predict.** Their R² values are close to zero, so the models mostly forecast typical values.
- **Results depend on the season.** On the earlier window (2026-10-25 to 2026-11-24), the Random Forest won for AQI with an RMSE of 25.05 against a baseline of 31.95.

### Main SHAP drivers

SHAP values are computed on the Random Forest for every target using up to 200 validation rows, including targets where another family is in production. For AQI and precipitation, they therefore explain the Random Forest and not the active LSTM.

| Target | Strongest features (mean absolute SHAP) |
| :--- | :--- |
| `us_aqi` | `us_aqi` (30.523), `temperature_2m_roll_mean_24h` (5.200), `pm10` (5.002) |
| `temperature_2m` | `temperature_2m` (8.999), `temperature_2m_lag_24h` (0.149), `uv_index_roll_mean_24h` (0.144) |
| `precipitation_mm` | `precipitation_probability` (0.048), `surface_pressure` (0.046), `wind_dir_cos` (0.016) |
| `precipitation_probability` | `precipitation_probability` (4.281), `surface_pressure` (2.593), `cloud_cover` (1.990) |
| `relative_humidity_2m` | `relative_humidity_2m` (13.205), `relative_humidity_2m_lag_24h` (0.982), `cloud_cover` (0.891) |
| `uv_index` | `uv_index` (0.859), `uv_index_lag_24h` (0.301), `uv_index_roll_mean_24h` (0.013) |
| `wind_speed_10m` | `wind_speed_10m` (0.544), `surface_pressure` (0.494), `month_cos` (0.378) |
| `wind_dir_sin` | `surface_pressure` (0.232), `wind_dir_sin` (0.178), `temperature_2m_roll_mean_24h` (0.082) |
| `wind_dir_cos` | `temperature_2m_roll_mean_24h` (0.132), `wind_dir_cos` (0.083), `uv_index_diff_3h` (0.046) |

The current value of a metric is its strongest predictor for six of the nine targets, which is why the naive baseline is competitive. For AQI, warmer recent weather lowers the forecast (direction correlation -0.77), which matches Lahore's winter smog season.

## 4. Engineering issues and fixes

| Problem | Fix |
| :--- | :--- |
| Two years of hourly history is too much for one API request | The backfill uses 90-day chunks, retries with exponential backoff, and removes duplicate hours |
| Wind direction wraps from 359 to 0 degrees | Models predict the sine and cosine, and errors are measured on the circle |
| Validation rows could leak into training through 24-hour targets | A 24-hour embargo separates the two. The LSTM still reads the real 24 hours before each forecast as input |
| In dry months, a baseline RMSE of zero makes percentage improvement undefined | Improvement is reported as 0.0 when the baseline RMSE is effectively zero |
| Rain is zero in most hours, so the usual ten PSI bins collapse | Drift for such a metric uses two bins, "at the minimum" and "above it", with a half-count floor so that an ordinary dry week does not look like drift |
| After retraining, errors from the old model would keep triggering drift | Model drift uses only forecasts from the active model version |
| The Llama models first chosen on Groq were deprecated | The client moved to `openai/gpt-oss-120b` with `openai/gpt-oss-20b` as backup, then a fixed template |
| Saved Random Forest files depend on the scikit-learn version that wrote them | scikit-learn is pinned to 1.9.1 and Hopsworks to the 5.2 series. The six failed pipeline runs before this commit were followed by successful runs after it |
| Scheduled jobs on GitHub start late or not at all | The daily report is due on the first run after 02:00 UTC that finds none written, not at a fixed hour |
| Skipped hourly runs left 44 missing hours in the feature table, and the LSTM in v3 needs 24 hours in a row | Each hourly run now also fills hours missing from the last 72, using only fully observed data. A dry run against live data selected 47 rows (those 44 and the latest 3), all fused and none imputed |
| Torch, Prophet, and SHAP are too heavy for the free dashboard host | The dashboard has its own requirements file, never imports pipeline code, and downloads only four small JSON files from the model bundle |

## 5. Agent performance

### LLM calls

| Measure | Value |
| :--- | :--- |
| Calls logged | 4 (2 alerts, 2 weather reports) |
| Successful | 4 of 4, all with `openai/gpt-oss-120b` |
| Template fallbacks | 0 |
| Failed calls | 0 |
| Latency | 488 ms minimum, 681 ms mean, 958 ms maximum |

Four calls show that the path works. They are not enough to estimate reliability.

### Alert and report quality

Both alerts reported the correct peak and time from the forecast, and used the three required sections (General Public, Sensitive Groups, Outdoor Workers):

- 2026-12-24: `us_aqi:severe`, peak 234.3
- 2026-12-26: `us_aqi:warning`, peak 164.6

The text also shows weaknesses:

- **Invented timing.** The 24 December report placed the temperature low in "early Thursday", but the forecast period began on Thursday at 16:00 PKT. The prompt gives the time of each high but not of each low.
- **Overstated duration.** The 26 December alert called the air unhealthy "for the next 24 hours". Only 10 hours were available, and the forecast fell as low as 142.3, below the threshold of 150.
- **Contradictory rain figures.** The 26 December report gave 5.7 mm of rain with a 1% chance of rain. Rain amount and probability come from separate models, and nothing makes them agree.

Alerts repeat only after 6 hours or when a hazard becomes more severe. The two live alerts were about 45 hours apart, so this rule has been exercised only in the automated tests.

### Drift monitoring

Two runs have been logged. Scores above the PSI threshold of 0.25 are in bold.

| Metric | PSI, 2026-12-24 | PSI, 2026-12-26 |
| :--- | ---: | ---: |
| `us_aqi` | **1.346** | **2.166** |
| `temperature_2m` | **0.944** | **0.831** |
| `precipitation_mm` | 0.015 | 0.037 |
| `relative_humidity_2m` | **0.294** | **0.277** |
| `uv_index` | 0.025 | 0.079 |
| `wind_speed_10m` | 0.060 | 0.076 |

- **Cause:** the check compares the last 7 days with the 30 days before them. In December that picks up normal cooling and worsening smog as well as real problems, so frequent alerts in winter are expected.
- **Retraining:** the first run logged `retrain_trigger_failed`, meaning the request to GitHub was not accepted or not configured. The second logged `retrain_triggered`, and a training run started at 08:03 UTC and succeeded.
- **Cooldown:** a 24-hour cooldown prevents repeated retraining.
- **Model drift:** not measured yet. It needs at least 24 forecast hours with matching observations from the active model version, so all 12 logged scores are zero placeholders. The dashboard shows them as "Not enough realized forecasts yet".

## 6. Current limits

- Bundle v3 had not issued a forecast at the time of the snapshot. All 208 rows in the forecast ledger (26 forecast hours of 8 metrics) came from v2.
- Forecast coverage depends on GitHub's schedule. The gap repair fixes the stored history, but a skipped run still delays new forecasts.
- OpenWeather's pollution history stopped responding for start times more than about 72 hours back during testing on 2026-12-26. Hourly runs stay inside that range. A longer backfill would currently be labeled `open_meteo_only`.
