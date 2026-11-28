import polars as pl
from src.stream_simulator import generate_telemetry_stream
from src.anomaly_detector import detect_anomalies
from src.root_cause_engine import attribute_root_causes


def test_end_to_end_detection_and_rca():
    df, meta = generate_telemetry_stream(days=14, freq_minutes=15, inject_incident=True, seed=42)
    scored = detect_anomalies(df)
    alerts = scored.filter(pl.col("consensus_alert"))
    assert alerts.height >= 12, "Detector missed injected outage intervals"

    rca = attribute_root_causes(df, meta["start"], meta["end"])
    top = rca.row(0, named=True)
    assert top["device"] == "Android"
    assert top["region"] == "Tier-2"
    assert top["payment_gateway"] == "UPI"
    assert top["attribution_share_pct"] > 70.0
