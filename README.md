# Quantum ELS Desk (Streamlit)

A web app that prices a **worst-of step-down autocallable ELS** with **classical Monte Carlo**, and
shows alongside it a **theoretical sample-efficiency comparison for quantum amplitude estimation
(1/√N vs 1/N)**.

> Price, Greeks and loss risk are all computed with classical Monte Carlo.
> The "quantum sample-efficiency" panel is a **theoretical scaling comparison** based on the cited
> complexity results — it is not an actual quantum-circuit simulation. (See the app's "Theory" tab.)

## Files
- `app.py` — Streamlit UI (Theory tab + Pricer tab)
- `core.py` — numeric engine (multi-asset GBM Monte Carlo, Greeks, CSV stats, quantum panel)
- `requirements.txt`
- `.streamlit/config.toml` — dark theme

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
This opens http://localhost:8501 in your browser.

## Deploy on Streamlit Community Cloud
1. Push this folder (`app.py`, `core.py`, `requirements.txt`, `.streamlit/`) to a GitHub repo.
2. At https://share.streamlit.io choose **New app** → select repo/branch → set the Main file path to `app.py`.
3. Deploy. `requirements.txt` is installed automatically.

## How to use
1. On the **Pricer** tab, pick a data source.
   - **Sample (synthetic)**: 504-day synthetic 3-asset data; volatility and correlation are estimated automatically.
   - **Upload CSV**: a CSV with header rows of price (close) columns. Volatility/correlation are estimated from log returns (252 trading days/year).
   - **Manual entry**: type values directly into the table.
2. Set the assets, correlation, and ELS terms (notional, maturity, observations, coupon, rate, knock-in, step-down barriers).
3. Choose the path count, monitoring frequency, and whether to compute Greeks, then press **Run**.

Outputs: fair-value PV, fair (par) coupon, maturity loss probability and expected loss, expected annual
return and holding period, worst-of paths chart, outcome distribution, total-return distribution,
Greeks (Δ·Γ·ν·ρ), and the quantum sample-efficiency comparison.

## CSV format example
```
Date,IndexA,IndexB,IndexC
2024-01-02,100.0,200.5,55.1
2024-01-03,100.8,199.7,55.4
...
```
Date columns are ignored automatically; only numeric price columns are treated as underlyings (up to 4).

## Model notes
- Risk-neutral GBM, correlation applied via Cholesky decomposition.
- PV is linear in the coupon c (PV(c) = A + c·B), so a single simulation yields the fair coupon at the same time.
- Greeks use common-random-number (CRN) bump-revalue. A fixed seed gives low-variance differences.
