import numpy as np
import polars as pl
from datetime import datetime, timedelta


def generate_telemetry_stream(
    days: int = 30,
    freq_minutes: int = 15,
    inject_incident: bool = True,
    incident_start_hours_ago: int = 6,
    incident_duration_hours: int = 4,
    seed: int = 42,
) -> tuple[pl.DataFrame, dict]:
    """
    Generates multi-dimensional payment & API telemetry with diurnal/weekly seasonality
    and an optional ground-truth localized incident for RCA benchmarking.
    """
    rng = np.random.default_rng(seed)

    devices = ["Android", "iOS", "Web"]
    regions = ["Tier-1", "Tier-2", "Tier-3"]
    gateways = ["UPI", "Card", "NetBanking"]

    end_time = datetime(2026, 11, 28, 9, 0, 0)
    start_time = end_time - timedelta(days=days)
    n_steps = int((days * 24 * 60) / freq_minutes)
    timestamps = [start_time + timedelta(minutes=freq_minutes * i) for i in range(n_steps)]

    # Build Cartesian product of timestamps x segments using Polars
    ts_df = pl.DataFrame({"timestamp": timestamps})
    seg_df = pl.DataFrame(
        [
            {"device": d, "region": r, "payment_gateway": g}
            for d in devices
            for r in regions
            for g in gateways
        ]
    )
    df = ts_df.join(seg_df, how="cross")
    n_rows = len(df)

    # Extract temporal features for realistic seasonality
    hours = df["timestamp"].dt.hour().to_numpy()
    weekdays = df["timestamp"].dt.weekday().to_numpy()  # 0=Mon, 6=Sun

    # Diurnal traffic curve (peaks around 1 PM and 9 PM, dips at 4 AM)
    diurnal = 1.0 + 0.35 * np.sin((hours - 9) * np.pi / 12) + 0.15 * np.cos((hours - 21) * np.pi / 6)
    weekend_boost = np.where(weekdays >= 5, 1.18, 1.0)

    # Segment traffic weights
    dev_arr = df["device"].to_numpy()
    reg_arr = df["region"].to_numpy()
    gw_arr = df["payment_gateway"].to_numpy()

    dev_weight = np.select([dev_arr == "Android", dev_arr == "iOS"], [0.55, 0.25], default=0.20)
    reg_weight = np.select([reg_arr == "Tier-1", reg_arr == "Tier-2"], [0.45, 0.35], default=0.20)
    gw_weight = np.select([gw_arr == "UPI", gw_arr == "Card"], [0.60, 0.25], default=0.15)

    expected_txns = 12000 * diurnal * weekend_boost * dev_weight * reg_weight * gw_weight
    total_txns = np.maximum(10, rng.poisson(expected_txns))

    # Baseline failure rate (~1.8% with slight gateway/region variation)
    base_fail_rate = (
        0.015
        + np.where(gw_arr == "NetBanking", 0.008, 0.0)
        + np.where(reg_arr == "Tier-3", 0.004, 0.0)
        + rng.normal(0, 0.0015, size=n_rows)
    )
    base_fail_rate = np.clip(base_fail_rate, 0.002, 0.15)

    # Baseline P95 latency (ms)
    latency_ms = (
        180.0
        + 35.0 * diurnal
        + np.where(gw_arr == "NetBanking", 60.0, 0.0)
        + np.where(reg_arr == "Tier-3", 25.0, 0.0)
        + rng.normal(0, 12.0, size=n_rows)
    )

    incident_meta = {"injected": False}

    if inject_incident:
        inc_start = end_time - timedelta(hours=incident_start_hours_ago)
        inc_end = inc_start + timedelta(hours=incident_duration_hours)
        ts_arr = df["timestamp"].to_numpy()

        time_mask = (ts_arr >= np.datetime64(inc_start)) & (ts_arr < np.datetime64(inc_end))
        # Target root-cause slice: Android + Tier-2 + UPI (plus slight spillover to Android + Tier-3 + UPI)
        primary_slice = (dev_arr == "Android") & (reg_arr == "Tier-2") & (gw_arr == "UPI")
        secondary_slice = (dev_arr == "Android") & (reg_arr == "Tier-3") & (gw_arr == "UPI")

        base_fail_rate = np.where(time_mask & primary_slice, base_fail_rate + 0.145, base_fail_rate)
        base_fail_rate = np.where(time_mask & secondary_slice, base_fail_rate + 0.045, base_fail_rate)

        latency_ms = np.where(time_mask & primary_slice, latency_ms + 340.0 + rng.normal(0, 25, n_rows), latency_ms)
        latency_ms = np.where(time_mask & secondary_slice, latency_ms + 110.0 + rng.normal(0, 15, n_rows), latency_ms)

        incident_meta = {
            "injected": True,
            "start": str(inc_start),
            "end": str(inc_end),
            "primary_root_cause": {"device": "Android", "region": "Tier-2", "payment_gateway": "UPI"},
            "secondary_root_cause": {"device": "Android", "region": "Tier-3", "payment_gateway": "UPI"},
        }

    failed_txns = rng.binomial(total_txns, np.clip(base_fail_rate, 0.0, 0.95))

    df = df.with_columns(
        [
            pl.Series("total_txns", total_txns, dtype=pl.Int64),
            pl.Series("failed_txns", failed_txns, dtype=pl.Int64),
            pl.Series("latency_ms", np.round(latency_ms, 2), dtype=pl.Float64),
        ]
    ).with_columns(
        (pl.col("failed_txns") / pl.col("total_txns") * 100.0).round(4).alias("failure_rate_pct")
    )

    return df, incident_meta
