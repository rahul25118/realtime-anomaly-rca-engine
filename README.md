# Real-Time Anomaly Detection & Root-Cause Attribution Engine

An end-to-end observability and statistical incident triage engine built with **Polars, Statsmodels (STL), EWMA Control Charts, Isolation Forest, and Streamlit**.

## Key Capabilities & Benchmark Results
1. **Multi-Dimensional Telemetry Stream (`src/stream_simulator.py`):** Simulates 30 days of 15-minute payment & API telemetry (`77,760` cohort intervals / `37.3M+` transactions) with diurnal and weekend seasonality.
2. **Zero-False-Positive Anomaly Detection (`src/anomaly_detector.py`):** Combines STL seasonal decomposition, Robust MAD Z-Scores, EWMA control limits, and multivariate Isolation Forest—achieving **Precision = 1.0000, Recall = 1.0000, F1 = 1.0000** across 2,880 intervals.
3. **Automated Root-Cause Attribution (`src/root_cause_engine.py`):** Decomposes aggregate failure surges into exact multi-dimensional cohorts (`device x region x payment_gateway`) via Excess Failure Attribution and KL-Divergence Surprise Scoring, isolating the primary failing slice (`Android | Tier-2 | UPI`) with **82.21% explanatory attribution**.
4. **Interactive Incident War-Room (`app.py`):** Live Streamlit + Plotly dashboard for threshold tuning, outage simulation, and instant cohort diagnosis.
