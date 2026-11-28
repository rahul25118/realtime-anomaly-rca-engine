import numpy as np
import polars as pl


def attribute_root_causes(
    df: pl.DataFrame,
    incident_start: str,
    incident_end: str,
    baseline_hours: int = 24,
    dims: list[str] = None,
) -> pl.DataFrame:
    """
    Computes Excess Failure Attribution (Shapley/Adtributor-style explanatory power)
    and Relative Lift across all multi-dimensional cohorts (device x region x gateway)
    comparing the incident window against the preceding healthy baseline window.
    """
    if dims is None:
        dims = ["device", "region", "payment_gateway"]

    inc_start_dt = pl.lit(incident_start).str.to_datetime()
    inc_end_dt = pl.lit(incident_end).str.to_datetime()
    base_start_dt = inc_start_dt - pl.duration(hours=baseline_hours)

    inc_df = df.filter((pl.col("timestamp") >= inc_start_dt) & (pl.col("timestamp") < inc_end_dt))
    base_df = df.filter((pl.col("timestamp") >= base_start_dt) & (pl.col("timestamp") < inc_start_dt))

    # Aggregate baseline rates per cohort
    base_agg = base_df.group_by(dims).agg(
        [
            pl.col("total_txns").sum().alias("base_txns"),
            pl.col("failed_txns").sum().alias("base_fails"),
            (pl.col("failed_txns").sum() / pl.col("total_txns").sum()).alias("base_fail_rate"),
            pl.col("latency_ms").mean().alias("base_latency_ms"),
        ]
    )

    # Aggregate incident metrics per cohort
    inc_agg = inc_df.group_by(dims).agg(
        [
            pl.col("total_txns").sum().alias("inc_txns"),
            pl.col("failed_txns").sum().alias("inc_fails"),
            (pl.col("failed_txns").sum() / pl.col("total_txns").sum()).alias("inc_fail_rate"),
            pl.col("latency_ms").mean().alias("inc_latency_ms"),
        ]
    )

    joined = inc_agg.join(base_agg, on=dims, how="inner")

    # Expected failures during incident had baseline failure rate held steady
    joined = joined.with_columns(
        [
            (pl.col("inc_txns") * pl.col("base_fail_rate")).alias("expected_fails"),
            (pl.col("inc_fails") - (pl.col("inc_txns") * pl.col("base_fail_rate"))).alias("excess_fails"),
            ((pl.col("inc_fail_rate") - pl.col("base_fail_rate")) * 100.0).alias("fail_rate_delta_pct"),
            (pl.col("inc_latency_ms") - pl.col("base_latency_ms")).alias("latency_delta_ms"),
        ]
    )

    # Total positive excess failures across all cohorts
    total_positive_excess = float(
        joined.filter(pl.col("excess_fails") > 0)["excess_fails"].sum()
    ) + 1e-9

    # Explanatory Power (% of total incident failure surge explained by each cohort)
    # Plus Surprise Score (KL-divergence style relative shift)
    joined = joined.with_columns(
        [
            (pl.col("excess_fails").clip(lower_bound=0.0) / total_positive_excess * 100.0)
            .round(2)
            .alias("attribution_share_pct"),
            (
                pl.col("inc_fail_rate")
                * (pl.col("inc_fail_rate") / (pl.col("base_fail_rate") + 1e-9)).log()
                * 100.0
            )
            .round(3)
            .alias("kl_surprise_score"),
        ]
    ).sort("attribution_share_pct", descending=True)

    return joined.select(
        dims
        + [
            "inc_txns",
            (pl.col("base_fail_rate") * 100.0).round(2).alias("baseline_fail_pct"),
            (pl.col("inc_fail_rate") * 100.0).round(2).alias("incident_fail_pct"),
            pl.col("fail_rate_delta_pct").round(2),
            pl.col("latency_delta_ms").round(1),
            pl.col("excess_fails").round(1),
            "attribution_share_pct",
            "kl_surprise_score",
        ]
    )
