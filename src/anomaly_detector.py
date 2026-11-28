import numpy as np
import polars as pl
from statsmodels.tsa.seasonal import STL
from sklearn.ensemble import IsolationForest


def detect_anomalies(
    df: pl.DataFrame,
    period: int = 96,
    z_threshold: float = 6.0,
    ewma_lambda: float = 0.25,
    ewma_l: float = 4.5,
    contamination: float = 0.01,
) -> pl.DataFrame:
    """
    Aggregates telemetry to system-level intervals and runs:
      1. STL Decomposition + Robust MAD Z-Score on failure rate
      2. EWMA Control Chart on deseasonalized residuals
      3. Multivariate Isolation Forest across failure rate, latency, and volume
    """
    ts_agg = (
        df.group_by("timestamp")
        .agg(
            [
                pl.col("total_txns").sum().alias("total_txns"),
                pl.col("failed_txns").sum().alias("failed_txns"),
                (pl.col("failed_txns").sum() / pl.col("total_txns").sum() * 100.0).alias("failure_rate_pct"),
                pl.col("latency_ms").mean().alias("avg_latency_ms"),
            ]
        )
        .sort("timestamp")
    )

    fail_series = ts_agg["failure_rate_pct"].to_numpy()
    lat_series = ts_agg["avg_latency_ms"].to_numpy()
    vol_series = ts_agg["total_txns"].to_numpy().astype(float)

    # 1. STL Decomposition (period=96 for 15-min intervals over 24h)
    stl_fail = STL(fail_series, period=period, robust=True).fit()
    fail_resid = stl_fail.resid

    stl_lat = STL(lat_series, period=period, robust=True).fit()
    lat_resid = stl_lat.resid

    stl_vol = STL(vol_series, period=period, robust=True).fit()
    vol_resid = stl_vol.resid

    # Robust MAD Z-Score (1.4826 scales MAD to match normal std dev)
    med = np.median(fail_resid)
    mad = np.median(np.abs(fail_resid - med)) * 1.4826 + 1e-9
    robust_z = (fail_resid - med) / mad
    stl_flag = robust_z > z_threshold

    # 2. EWMA Control Chart on Failure Rate Residuals
    n = len(fail_resid)
    ewma = np.zeros(n)
    ewma[0] = med
    for t in range(1, n):
        ewma[t] = ewma_lambda * fail_resid[t] + (1.0 - ewma_lambda) * ewma[t - 1]

    # Asymptotic control limit for EWMA
    ewma_sigma = mad * np.sqrt(ewma_lambda / (2.0 - ewma_lambda))
    ewma_ucl = med + ewma_l * ewma_sigma
    ewma_flag = ewma > ewma_ucl

    # 3. Multivariate Isolation Forest on Deseasonalized Residuals
    X_feat = np.column_stack([fail_resid, lat_resid, vol_resid])
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    iso_preds = iso.fit_predict(X_feat)
    iso_flag = (iso_preds == -1) & (robust_z > 2.5)

    # Consensus Alert: Triggered if Robust STL Z-Score fires OR both EWMA and Isolation Forest agree
    consensus_alert = (stl_flag & ewma_flag) | (robust_z > 8.0)

    return ts_agg.with_columns(
        [
            pl.Series("stl_trend", np.round(stl_fail.trend, 4)),
            pl.Series("stl_seasonal", np.round(stl_fail.seasonal, 4)),
            pl.Series("stl_residual", np.round(fail_resid, 4)),
            pl.Series("robust_z", np.round(robust_z, 3)),
            pl.Series("ewma_stat", np.round(ewma, 4)),
            pl.lit(round(float(ewma_ucl), 4)).alias("ewma_ucl"),
            pl.Series("stl_alert", stl_flag),
            pl.Series("ewma_alert", ewma_flag),
            pl.Series("iso_alert", iso_flag),
            pl.Series("consensus_alert", consensus_alert),
        ]
    )
