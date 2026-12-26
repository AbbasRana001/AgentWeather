import data_loader
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import transforms as tf

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
RED, NEUTRAL, INK, MUTED, GRID = "#ec4647", "#f0f0f0", "#1C1F24", "#5B6470", "#E6E9ED"
METRIC_COLORS = dict(zip(tf.CORE_METRICS, (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN), strict=True))
METRIC_LABELS = {
    "us_aqi": "Air quality index (US AQI)",
    "temperature_2m": "Temperature (°C)",
    "precipitation_mm": "Precipitation (mm/h)",
    "precipitation_probability": "Rain probability (%)",
    "relative_humidity_2m": "Relative humidity (%)",
    "uv_index": "UV index",
    "wind_speed_10m": "Wind speed (km/h)",
    "wind_dir_sin": "Wind direction (sine)",
    "wind_dir_cos": "Wind direction (cosine)",
}
FAMILY_LABELS = {"naive": "Naive baseline", "prophet": "Prophet", "random_forest": "Random Forest", "lstm": "LSTM"}
AQI_LINES = (
    (100, "Sensitive groups"),
    (150, "Unhealthy"),
    (200, "Very unhealthy"),
    (300, "Hazardous"),
)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
TIME_FORMAT = "%d %b %Y, %H:%M PKT"


def pkt_text(stamp):
    return tf.to_pkt(pd.Series([stamp])).iloc[0].strftime(TIME_FORMAT)


def number(value, spec=".1f", unit=""):
    return "n/a" if value is None or pd.isna(value) else f"{value:{spec}}{unit}"


def base_figure(title, height=320, **layout):
    figure = go.Figure()
    figure.update_layout(
        title={"text": title, "font": {"size": 15, "color": INK}},
        height=height,
        margin={"l": 10, "r": 10, "t": 64, "b": 10},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": MUTED},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
        **layout,
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def line(x, y, name, color, unit="", **extra):
    settings = {
        "mode": "lines+markers",
        "line": {"color": color, "width": 2},
        "marker": {"size": 5},
        "hovertemplate": f"%{{y:.1f}}{unit}",
    }
    return go.Scatter(x=x, y=y, name=name, connectgaps=False, **{**settings, **extra})


def threshold(figure, value, label):
    figure.update_layout(margin_r=130)
    figure.add_hline(
        y=value,
        line={"color": MUTED, "width": 1, "dash": "dash"},
        annotation={"text": label, "font": {"size": 11, "color": MUTED}},
        annotation_position="right",
    )


def forecast_charts(wide):
    grid = tf.hourly_grid(wide)
    # Plotly would otherwise convert timezone-aware values back to UTC labels
    hours = grid["target_time_pkt"].dt.tz_localize(None)

    aqi = base_figure("Air quality index (US AQI)", height=360)
    aqi.add_trace(line(hours, grid["us_aqi"], "US AQI", BLUE))
    for value, label in AQI_LINES:
        threshold(aqi, value, label)
    aqi.update_yaxes(range=[0, max(330.0, grid["us_aqi"].max() * 1.1)])
    st.plotly_chart(aqi, key="aqi")

    left, right = st.columns(2)
    temperature = base_figure("Temperature (°C)")
    temperature.add_trace(line(hours, grid["temperature_2m"], "Temperature", ORANGE, " °C"))
    left.plotly_chart(temperature, key="temperature")
    humidity = base_figure("Relative humidity (%)")
    humidity.add_trace(line(hours, grid["relative_humidity_2m"], "Relative humidity", BLUE, "%"))
    humidity.update_yaxes(range=[0, 105])
    right.plotly_chart(humidity, key="humidity")

    rain = base_figure(
        "Precipitation (bars, mm) and rain probability (line, %)",
        yaxis={"title": "mm", "rangemode": "tozero"},
        yaxis2={"title": "%", "overlaying": "y", "side": "right", "range": [0, 100], "dtick": 25, "tickmode": "linear", "showgrid": False},
    )
    rain.add_trace(
        go.Bar(
            x=hours,
            y=grid["precipitation_mm"],
            name="Precipitation (mm)",
            marker={"color": BLUE},
            hovertemplate="%{y:.2f} mm",
        )
    )
    rain.add_trace(
        line(hours, grid["precipitation_probability"], "Rain probability (%)", ORANGE, "%", yaxis="y2")
    )
    st.plotly_chart(rain, key="rain")

    left, right = st.columns(2)
    uv = base_figure("UV index")
    uv.add_trace(line(hours, grid["uv_index"], "UV index", YELLOW))
    uv.update_yaxes(rangemode="tozero")
    left.plotly_chart(uv, key="uv")
    wind = base_figure("Wind speed (km/h)")
    wind.add_trace(
        line(
            hours,
            grid["wind_speed_10m"],
            "Wind speed",
            AQUA,
            customdata=grid["wind_direction_10m"].map(tf.degrees_to_cardinal),
            hovertemplate="%{y:.1f} km/h from %{customdata}",
        )
    )
    wind.update_yaxes(rangemode="tozero")
    right.plotly_chart(wind, key="wind")

    with st.expander("Hourly forecast table"):
        table = wide.assign(
            time=wide["target_time_pkt"].dt.strftime(TIME_FORMAT),
            wind_from=wide["wind_direction_10m"].map(tf.degrees_to_cardinal),
        )
        columns = [m for m in tf.DISPLAY_METRICS if m != "wind_direction_10m"]
        table = table[["time", *columns, "wind_from"]].round(1)
        st.dataframe(
            table.rename(columns={**METRIC_LABELS, "time": "Time (PKT)", "wind_from": "Wind from"}), hide_index=True
        )


def agent_text(entry):
    with st.container(border=True):
        source = "Template fallback" if entry["status"] == "fallback" else entry["model_name"]
        st.caption(f"Issued {pkt_text(entry['timestamp_utc'])} | Source: {source}")
        st.text(entry["response"])


def empty_state(source, errors, message):
    if source in errors:
        st.warning(f"{source} could not be loaded, so this section is unavailable.")
    else:
        st.info(message)


def log_table(rows, columns, source, errors, empty_message, limit=50):
    if rows.empty:
        empty_state(source, errors, empty_message)
        return
    rows = tf.newest_first(rows).head(limit)
    rows = rows.assign(timestamp_pkt=rows["timestamp_utc"].map(pkt_text))
    st.dataframe(rows[["timestamp_pkt", *columns]].round(3), hide_index=True)


def header(ledger, bundle):
    st.title("AgentWeather — Lahore 24-Hour Weather Report")
    issued, version, refresh = st.columns([3, 3, 1], vertical_alignment="center")
    if ledger.empty:
        issued.markdown("**Last forecast issued:** n/a")
    else:
        newest = ledger.loc[ledger["issued_at_utc"].idxmax()]
        issued.markdown(
            f"**Last forecast issued:** {pkt_text(newest['issued_at_utc'])} (model v{int(newest['model_version'])})"
        )
    version.markdown(f"**Active model bundle:** {'v' + str(bundle['version']) if bundle else 'n/a'}")
    if refresh.button("Refresh Data"):
        st.cache_data.clear()
        st.rerun()


def hazard_text(hazards):
    return ", ".join(f"{label} ({severity})" for label, severity in hazards)


def hazard_banner(hazards, alert, stale):
    guidance = "See the Agent Activity & Alerts tab for guidance."
    if hazards:
        st.warning(f"Forecast hazards: {hazard_text(hazards)}. {guidance}")
    elif stale and alert is not None:
        st.warning(f"Hazard alert issued {pkt_text(alert['timestamp_utc'])}. {guidance}")


def forecast_status(wide, stale):
    if wide.empty:
        st.warning("No forecasts are available yet.")
        return
    period = f"{pkt_text(wide['target_timestamp_utc'].iloc[0])} to {pkt_text(wide['target_timestamp_utc'].iloc[-1])}"
    if stale:
        st.warning(f"The forecast is out of date. Showing the latest stored hours: {period}.")
    elif len(wide) < tf.HORIZON_HOURS:
        st.info(f"{len(wide)} of {tf.HORIZON_HOURS} forecast hours are available: {period}.")
    else:
        st.caption(f"Forecast period: {period}")


def kpi_banner(kpis):
    cards = [
        ("Peak AQI", number(kpis["peak_aqi"], ".0f"), kpis["aqi_category"]),
        (
            "Temperature (min / max)",
            f"{number(kpis['temp_min'], '.0f')} / {number(kpis['temp_max'], '.0f', ' °C')}",
            None,
        ),
        (
            "Precipitation",
            number(kpis["precip_total"], ".1f", " mm"),
            f"Max probability {number(kpis['precip_prob_max'], '.0f', '%')}",
        ),
        ("Average humidity", number(kpis["humidity_mean"], ".0f", "%"), None),
        ("Peak UV index", number(kpis["peak_uv"]), None),
        (
            "Peak wind",
            number(kpis["peak_wind"], ".0f", " km/h"),
            kpis["peak_wind_direction"] and f"From {kpis['peak_wind_direction']}",
        ),
    ]
    for column, (label, value, note) in zip(st.columns(6), cards, strict=True):
        with column.container(border=True, height=150):
            st.metric(label, value)
            if note:
                st.caption(note)


def forecast_tab(wide, call_log, errors):
    st.subheader("Weather report")
    report = tf.get_latest_agent_output(call_log, "weather_report")
    if report is None:
        empty_state(
            "agent_call_log",
            errors,
            "No weather report has been generated yet. The charts below show the raw forecast.",
        )
    else:
        agent_text(report)
    st.subheader("Hourly forecast")
    if wide.empty:
        st.info("Charts will appear once a forecast has been issued.")
    else:
        forecast_charts(wide)


def agents_tab(call_log, alert, hazards, wide, stale, errors):
    st.subheader("Latest hazard alert")
    latest = tf.get_latest_agent_output(call_log, "alert")
    if hazards:
        st.warning(f"Forecast hazards: {hazard_text(hazards)}")
    elif stale:
        st.warning("Hazard status is unknown because no current forecast is available.")
    elif len(wide) < tf.HORIZON_HOURS:
        st.info(f"No active weather hazards in the {len(wide)} forecast hours available")
    else:
        st.info("No active weather hazards in the next 24 hours")
    if alert is not None and (hazards or stale):
        st.markdown(f"**Signature:** `{alert['alert_signature']}` | **Status:** {alert['status']}")
        agent_text(alert)
    elif latest is not None:
        st.caption("Most recent past alert")
        st.markdown(f"**Signature:** `{latest['alert_signature']}` | **Status:** {latest['status']}")
        agent_text(latest)

    st.subheader("Recent alert history")
    alerts = call_log if call_log.empty else call_log[call_log["agent_name"] == "alert"]
    log_table(alerts, ["alert_signature", "model_name", "status"], "agent_call_log", errors, "No alerts recorded yet")
    st.subheader("Recent agent calls")
    log_table(
        call_log,
        ["agent_name", "model_name", "latency_ms", "status"],
        "agent_call_log",
        errors,
        "No agent calls recorded yet",
    )


def scorecard_section(bundle):
    st.subheader("Model comparison")
    table = tf.scorecard(bundle)
    if table.empty:
        st.info("Model metrics are not available.")
        return
    window = bundle["metrics_report"].get("val_window", {})
    if window:
        st.caption(
            f"Validation window: {pkt_text(window['start_utc'])} to {pkt_text(window['end_utc'])},"
            f" {window['rows']} hourly forecasts. The best score in each row is highlighted."
        )
    active = pd.DataFrame(
        {
            "Target": table["target"].map(METRIC_LABELS),
            "Active model": table["active_family"].map(FAMILY_LABELS),
            "Validation RMSE": table["active_rmse"],
            "Origin": table["origin"],
            "Beats naive baseline": table["beats_naive"].map({True: "Yes", False: "No"}),
        }
    )
    st.dataframe(active.style.format({"Validation RMSE": "{:.3f}"}), hide_index=True)

    score = st.radio("Score", ["RMSE", "MAE", "R²"], horizontal=True)
    suffix = {"RMSE": "rmse", "MAE": "mae", "R²": "r2"}[score]
    names = list(FAMILY_LABELS.values())
    scores = pd.DataFrame({label: table[f"{family}_{suffix}"] for family, label in FAMILY_LABELS.items()})
    scores.insert(0, "Target", table["target"].map(METRIC_LABELS))
    styled = scores.style.format("{:.3f}", subset=names)
    highlight = styled.highlight_max if suffix == "r2" else styled.highlight_min
    st.dataframe(highlight(subset=names, axis=1, props="background-color: #cce3fd; font-weight: 600"), hide_index=True)

    wind = tf.circular_wind_errors(bundle)
    st.markdown("**Wind direction error in degrees (circular)**")
    st.dataframe(
        pd.DataFrame(
            {
                "Model": wind["family"].map(FAMILY_LABELS),
                "Circular MAE": wind["circular_mae"].round(1),
                "Circular RMSE": wind["circular_rmse"].round(1),
            }
        ),
        hide_index=True,
    )


def shap_section(summary):
    st.subheader("What drives each forecast (SHAP)")
    if not summary:
        st.info("SHAP results are not available.")
        return
    st.caption("Computed on the Random Forest for every target, including targets where another model is active.")
    target = st.selectbox("Metric", tf.TARGET_COLS, format_func=METRIC_LABELS.get, key="shap_metric")
    rows = pd.DataFrame(summary.get(target, []))
    if rows.empty:
        st.info("No SHAP results for this metric.")
        return
    figure = base_figure("Top 10 features by mean absolute SHAP value", height=420, barmode="overlay")
    for name, color, mask in (
        ("Higher feature value raises the forecast", BLUE, rows["direction_corr"] >= 0),
        ("Higher feature value lowers the forecast", RED, rows["direction_corr"] < 0),
    ):
        part = rows[mask]
        figure.add_trace(
            go.Bar(
                x=part["mean_abs_shap"],
                y=part["feature"],
                orientation="h",
                name=name,
                marker={"color": color},
                customdata=part["direction_corr"],
                hovertemplate="%{x:.3f} (direction correlation %{customdata:.2f})",
            )
        )
    figure.update_layout(hovermode="closest")
    figure.update_yaxes(categoryorder="array", categoryarray=rows["feature"][::-1].tolist(), showgrid=False)
    figure.update_xaxes(showgrid=True, gridcolor=GRID)
    st.plotly_chart(figure, key="shap")


def eda_section(eda):
    st.subheader("Training data")
    if not eda:
        st.info("The data summary is not available.")
        return
    info = eda["dataset"]
    span, rows, imputed = st.columns([2, 1, 1])
    span.metric("Time span", f"{info['start_utc'][:10]} to {info['end_utc'][:10]}")
    rows.metric("Hourly rows", f"{info['rows']:,}")
    imputed.metric("Imputed rows", f"{info['imputation_rate']:.2%}")
    counts = pd.Series(info["source_used_counts"])
    st.dataframe(
        pd.DataFrame({"Source": counts.index, "Rows": counts.values, "Share": (counts / counts.sum()).map("{:.1%}".format)}),
        hide_index=True,
    )

    metric = st.selectbox("Metric", tf.CORE_METRICS, format_func=METRIC_LABELS.get, key="eda_metric")
    left, right = st.columns(2)
    by_hour = {(int(hour) + 5) % 24: value for hour, value in eda["diurnal_profile"][metric].items()}
    hourly = base_figure("Average by hour of day (PKT)")
    hourly.add_trace(line(list(range(24)), [by_hour[h] for h in range(24)], METRIC_LABELS[metric], METRIC_COLORS[metric]))
    left.plotly_chart(hourly, key="diurnal")
    monthly = base_figure("Average by month")
    monthly.add_trace(
        go.Bar(
            x=MONTHS,
            y=[eda["seasonal_profile"][metric][str(m)] for m in range(1, 13)],
            name=METRIC_LABELS[metric],
            marker={"color": METRIC_COLORS[metric]},
            hovertemplate="%{y:.2f}",
        )
    )
    right.plotly_chart(monthly, key="seasonal")

    correlation = pd.DataFrame(eda["correlation"])
    heatmap = base_figure("Pearson correlation", height=560)
    heatmap.add_trace(
        go.Heatmap(
            z=correlation.to_numpy(),
            x=correlation.columns,
            y=correlation.index,
            zmin=-1,
            zmax=1,
            colorscale=[[0, RED], [0.5, NEUTRAL], [1, BLUE]],
            hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
        )
    )
    heatmap.update_layout(hovermode="closest")
    heatmap.update_yaxes(autorange="reversed")
    heatmap.update_layout(margin_b=130)
    heatmap.update_xaxes(tickangle=45)
    st.plotly_chart(heatmap, key="correlation")


def drift_history(drift_log, drift_type, title, limit, errors):
    rows = tf.measured_drift(drift_log, drift_type)
    if rows.empty:
        empty_state("drift_log", errors, f"{title}: no measurements recorded yet")
        return
    figure = base_figure(title, height=360)
    for metric in tf.CORE_METRICS:
        part = rows[rows["metric"] == metric].sort_values("timestamp_utc")
        stamps = tf.to_pkt(part["timestamp_utc"]).dt.tz_localize(None)
        figure.add_trace(
            line(stamps, part["score"], METRIC_LABELS[metric], METRIC_COLORS[metric], hovertemplate="%{y:.3f}")
        )
    threshold(figure, limit, f"Threshold {limit}")
    figure.update_yaxes(range=[0, max(rows["score"].max(), limit) * 1.15])
    st.plotly_chart(figure, key=drift_type)


def monitoring_tab(drift_log, call_log, errors):
    st.subheader("Current drift status")
    status = tf.latest_drift_status(drift_log)
    if status.empty:
        empty_state("drift_log", errors, "No drift checks recorded yet")
    else:
        st.caption(f"Checked {pkt_text(tf.newest_first(drift_log)['timestamp_utc'].iloc[0])}")
        st.dataframe(
            pd.DataFrame(
                {
                    "Metric": status["metric"].map(METRIC_LABELS),
                    f"Data drift PSI (threshold {tf.DATA_DRIFT_THRESHOLD})": status["psi"].map(lambda v: number(v, ".3f")),
                    "Data drift status": status["psi_status"],
                    f"Model drift RMSE ratio (threshold {tf.MODEL_DRIFT_THRESHOLD})": status["rmse_ratio"].map(
                        lambda v: number(v, ".2f")
                    ),
                    "Model drift status": status["rmse_status"],
                }
            ),
            hide_index=True,
        )
    drift_history(drift_log, "data_drift", "Data drift (PSI)", tf.DATA_DRIFT_THRESHOLD, errors)
    drift_history(drift_log, "model_drift", "Model drift (RMSE ratio)", tf.MODEL_DRIFT_THRESHOLD, errors)

    st.subheader("Drift events")
    log_table(
        tf.filter_drift_events(drift_log),
        ["metric", "drift_type", "score", "threshold", "action_taken"],
        "drift_log",
        errors,
        "No drift thresholds breached",
    )
    st.subheader("Failed agent calls")
    log_table(
        tf.filter_failed_calls(call_log),
        ["agent_name", "model_name", "latency_ms", "error_message"],
        "agent_call_log",
        errors,
        "0 failed LLM calls recorded",
    )


def main():
    st.set_page_config(page_title="AgentWeather - Lahore Forecast", layout="wide")
    missing = data_loader.missing_credentials()
    if missing:
        st.title("AgentWeather — Lahore 24-Hour Weather Report")
        st.error(f"Missing configuration: {', '.join(missing)}. Add them to the Streamlit secrets or a local .env file.")
        st.stop()

    errors = []
    ledger = data_loader.load_forecast_ledger(errors)
    call_log = data_loader.load_agent_call_log(errors)
    drift_log = data_loader.load_drift_log(errors)
    bundle = data_loader.load_model_bundle_metadata(errors)

    header(ledger, bundle)
    if errors:
        st.error(f"Could not load from Hopsworks: {', '.join(errors)}. Use Refresh Data to try again.")
    now = pd.Timestamp.now(tz="UTC")
    wide = tf.pivot_forecast_24h(ledger, now)
    stale = tf.is_stale(wide, now)
    forecast_status(wide, stale)
    kpi_banner(tf.compute_forecast_kpis(wide))
    alert = tf.active_alert(call_log, now)
    hazards = [] if stale else tf.forecast_hazards(wide)
    hazard_banner(hazards, alert, stale)

    forecast, agents, explain, monitoring = st.tabs(
        ["Forecast & Weather Report", "Agent Activity & Alerts", "EDA & Explainability", "Drift & Failure Monitoring"]
    )
    with forecast:
        forecast_tab(wide, call_log, errors)
    with agents:
        agents_tab(call_log, alert, hazards, wide, stale, errors)
    with explain:
        scorecard_section(bundle)
        shap_section(bundle.get("shap_summary"))
        eda_section(bundle.get("eda_summary"))
    with monitoring:
        monitoring_tab(drift_log, call_log, errors)


main()
