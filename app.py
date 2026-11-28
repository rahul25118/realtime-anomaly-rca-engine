from datetime import timedelta
import streamlit as st
import polars as pl
import plotly.graph_objects as go
from src.stream_simulator import generate_telemetry_stream
from src.anomaly_detector import detect_anomalies
from src.root_cause_engine import attribute_root_causes

st.set_page_config(
    page_title="Real-Time Anomaly Detection & RCA Engine",
    page_icon="🚨",
    layout="wide",
)

st.title("🚨 Real-Time Anomaly Detection & Root-Cause Attribution Engine")
st.caption("STL Seasonality Decomposition • Robust MAD Z-Score • EWMA Control Chart • Multi-Dimensional Attribution")

# Sidebar Controls
st.sidebar.header("Incident & Detector Controls")
inject_inc = st.sidebar.checkbox("Inject Live Outage Scenario", value=True)
inc_duration = st.sidebar.slider("Outage Duration (Hours)", min_value=1, max_value=8, value=4)
z_thresh = st.sidebar.slider("Robust Z-Score Threshold", min_value=3.5, max_value=10.0, value=6.0, step=0.5)
ewma_l = st.sidebar.slider("EWMA Control Limit (L)", min_value=2.5, max_value=6.0, value=4.5, step=0.5)

@st.cache_data
def load_stream(inject: bool, duration: int):
    return generate_telemetry_stream(
        days=30,
        freq_minutes=15,
        inject_incident=inject,
        incident_start_hours_ago=6,
        incident_duration_hours=duration,
        seed=42,
    )

df, meta = load_stream(inject_inc, inc_duration)
scored = detect_anomalies(df, z_threshold=z_thresh, ewma_l=ewma_l)

alerts_df = scored.filter(pl.col("consensus_alert"))
n_alerts = alerts_df.height
peak_z = float(scored["robust_z"].max())

# Determine analysis window for RCA
if n_alerts > 0:
    win_start = str(alerts_df["timestamp"].min())
    win_end = str(alerts_df["timestamp"].max())
    # Extend end by 15 mins to cover last interval
    win_end_dt = alerts_df["timestamp"].max()
    rca_df = attribute_root_causes(
        df,
        incident_start=win_start,
        incident_end=str(win_end_dt + timedelta(minutes=15)),
    )
    top_row = rca_df.row(0, named=True)
    top_cohort = f"{top_row['device']} | {top_row['region']} | {top_row['payment_gateway']}"
    top_share = f"{top_row['attribution_share_pct']:.1f}%"
    top_delta = f"+{top_row['fail_rate_delta_pct']:.2f}% fail | +{top_row['latency_delta_ms']:.0f} ms"
else:
    rca_df = None
    top_cohort = "None (System Healthy)"
    top_share = "0.0%"
    top_delta = "No active anomaly window"

# KPI Grid (2x2 so cohort labels never truncate on tablet/mobile screens)
r1c1, r1c2 = st.columns(2)
r1c1.metric("Triggered Alert Intervals", f"{n_alerts}", delta="Active Incident" if n_alerts > 0 else "Healthy", delta_color="inverse" if n_alerts > 0 else "normal")
r1c2.metric("Peak Robust Z-Score", f"{peak_z:.2f}", delta=f"Threshold: {z_thresh}")

r2c1, r2c2 = st.columns(2)
r2c1.metric("Primary Root-Cause Cohort", top_cohort)
r2c2.metric("Failure Surge Attribution", top_share, delta=top_delta, delta_color="inverse" if n_alerts > 0 else "off")

# Time-Series Plot (Last 7 Days for crisp zoom)
recent_scored = scored.tail(96 * 7)
ts_vals = recent_scored["timestamp"].to_list()
fail_vals = recent_scored["failure_rate_pct"].to_list()
trend_vals = (recent_scored["stl_trend"] + recent_scored["stl_seasonal"]).to_list()

fig = go.Figure()
fig.add_trace(go.Scatter(x=ts_vals, y=fail_vals, mode="lines", name="Observed Failure Rate (%)", line=dict(color="#1f77b4", width=1.8)))
fig.add_trace(go.Scatter(x=ts_vals, y=trend_vals, mode="lines", name="STL Expected Baseline (%)", line=dict(color="#2ca02c", width=1.2, dash="dash")))

alert_pts = recent_scored.filter(pl.col("consensus_alert"))
if alert_pts.height > 0:
    fig.add_trace(
        go.Scatter(
            x=alert_pts["timestamp"].to_list(),
            y=alert_pts["failure_rate_pct"].to_list(),
            mode="markers",
            name="Consensus Anomaly Alert",
            marker=dict(color="#d62728", size=9, symbol="circle"),
        )
    )

st.subheader("System-Wide Failure Rate vs. STL Seasonality Baseline (Last 7 Days)")
fig.update_layout(
    xaxis_title="Timestamp",
    yaxis_title="Failure Rate (%)",
    height=400,
    margin=dict(l=20, r=20, t=45, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
st.plotly_chart(fig, use_container_width=True)

# Root-Cause Attribution Table
st.subheader("Multi-Dimensional Root-Cause Attribution (Shapley / Excess-Failure Decomposition)")
if rca_df is not None:
    st.dataframe(rca_df.head(10).to_pandas(), use_container_width=True)
else:
    st.success("All telemetry cohorts operating within normal seasonal bounds.")
