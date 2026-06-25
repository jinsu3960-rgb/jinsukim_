"""
Quantum ELS Desk — Streamlit app
Worst-of step-down autocallable ELS · classical Monte Carlo pricing
+ a clearly-labelled theoretical quantum sample-efficiency comparison.

Run locally:   streamlit run app.py
"""

import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from core import (
    simulate_els, compute_greeks, sample_paths,
    stats_from_columns, make_sample_columns, quantum_panel,
)

# ----------------------------------------------------------------------
# Palette (mirrors the React version)
# ----------------------------------------------------------------------
C = dict(
    bg="#0B0E16", bg2="#10141F", panel="#151A28", panel2="#1B2233",
    line="#28304A", lineSoft="#1F2638", text="#E8EBF2", muted="#9AA3B8",
    faint="#5C657D", q="#8B7CF6", q2="#5BC8E8", gain="#34D399",
    loss="#F0616D", warn="#F2B45C",
)
SEED = 20260625

st.set_page_config(page_title="Quantum ELS Desk", page_icon="\u269B\uFE0F", layout="wide")

# ----------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------
st.markdown(f"""
<style>
:root {{
  --q:{C['q']}; --q2:{C['q2']}; --line:{C['line']}; --panel:{C['panel']};
  --panel2:{C['panel2']}; --muted:{C['muted']}; --faint:{C['faint']};
  --gain:{C['gain']}; --loss:{C['loss']}; --warn:{C['warn']}; --text:{C['text']};
}}
.block-container {{ padding-top: 1.4rem; max-width: 1280px; }}
.mono {{ font-variant-numeric: tabular-nums; font-family:'JetBrains Mono','SF Mono',ui-monospace,Menlo,Consolas,monospace; }}

.qe-header {{ border-bottom:1px solid var(--line); padding:6px 2px 16px; margin-bottom:10px;
  display:flex; align-items:center; gap:14px; }}
.qe-mark {{ width:38px; height:38px; border-radius:10px; display:grid; place-items:center;
  background:radial-gradient(circle at 30% 25%, rgba(139,124,246,.45), rgba(91,200,232,.12));
  border:1px solid var(--line); font-size:20px; }}
.qe-title {{ font-weight:700; font-size:18px; letter-spacing:-.01em; }}
.qe-sub {{ color:var(--muted); font-size:12.5px; }}

.eyebrow {{ font-size:10.5px; letter-spacing:.22em; text-transform:uppercase; color:var(--faint); font-weight:700; }}
.kbd {{ font-family:'JetBrains Mono',monospace; background:var(--panel2); border:1px solid var(--line);
  border-radius:6px; padding:1px 6px; font-size:12.5px; color:var(--q2); }}

.metrics {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; }}
.metric {{ background:linear-gradient(180deg,var(--panel2),var(--panel)); border:1px solid var(--line);
  border-radius:13px; padding:14px 15px; }}
.metric .k {{ font-size:10.5px; letter-spacing:.08em; text-transform:uppercase; color:var(--faint); font-weight:700; }}
.metric .v {{ font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums;
  font-size:25px; font-weight:600; margin-top:5px; letter-spacing:-.01em; }}
.metric .u {{ font-size:12px; color:var(--muted); margin-left:3px; }}
.metric .note {{ font-size:11px; color:var(--muted); margin-top:3px; }}

table.qt {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
table.qt th {{ text-align:right; color:var(--faint); font-weight:700; font-size:10.5px; letter-spacing:.05em;
  text-transform:uppercase; padding:6px 8px; border-bottom:1px solid var(--line); }}
table.qt td {{ text-align:right; padding:7px 8px; border-bottom:1px solid var(--lineSoft,#1F2638);
  font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; color:var(--text); }}
table.qt td.lbl {{ text-align:left; font-family:inherit; color:var(--text); }}

.note-box {{ display:flex; gap:10px; align-items:flex-start; background:rgba(242,180,92,.07);
  border:1px solid rgba(242,180,92,.3); border-radius:11px; padding:11px 13px; font-size:12.5px; color:var(--text); }}
.q-card {{ border:1px solid rgba(139,124,246,.35); border-radius:14px; padding:16px 18px;
  background:linear-gradient(180deg, rgba(139,124,246,.06), rgba(0,0,0,0)); }}
.small {{ font-size:12px; color:var(--muted); }}
.cmp {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin:14px 0; }}
.cmp .cell {{ border:1px solid var(--line); border-radius:12px; padding:14px; background:var(--panel); }}
.cmp .big {{ font-family:'JetBrains Mono',monospace; font-size:20px; font-weight:600; margin:4px 0; }}
hr {{ border-color: var(--line); }}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="qe-header"><div class="qe-mark">\u269B\uFE0F</div>'
    '<div><div class="qe-title">Quantum ELS Desk</div>'
    '<div class="qe-sub">Worst-of step-down ELS \u00B7 Monte Carlo pricing + quantum sample-efficiency analysis</div>'
    '</div></div>',
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Plotly helpers
# ----------------------------------------------------------------------
def base_layout(fig, height=300, ylog=False, xlog=False):
    fig.update_layout(
        height=height, margin=dict(l=10, r=14, t=12, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C["muted"], size=11),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=C["muted"], size=11)),
        hoverlabel=dict(bgcolor=C["panel2"], bordercolor=C["line"], font_size=12),
    )
    grid = dict(gridcolor=C["lineSoft"], zerolinecolor=C["line"],
                linecolor=C["line"], tickfont=dict(color=C["faint"], size=10))
    fig.update_xaxes(**grid, type="log" if xlog else "linear")
    fig.update_yaxes(**grid, type="log" if ylog else "linear")
    return fig


def bigN(x):
    if not np.isfinite(x):
        return "\u2013"
    if x >= 1e9: return f"{x/1e9:.1f}B"
    if x >= 1e6: return f"{x/1e6:.1f}M"
    if x >= 1e3: return f"{x/1e3:.1f}K"
    return str(int(round(x)))


def f2(x):
    return f"{x:.2f}" if np.isfinite(x) else "\u2013"


def f4(x):
    return f"{x:.4f}" if np.isfinite(x) else "\u2013"


# ======================================================================
# THEORY TAB
# ======================================================================
def render_theory():
    st.markdown(
        "An **ELS (equity-linked security)** is most commonly a **worst-of step-down autocallable**. "
        "It combines several underlying assets, path dependence (autocall and knock-in monitoring) and "
        "multiple observation dates, so no closed-form solution exists. The standard approach is therefore "
        "**Monte Carlo (MC)**: generate many price paths under the risk-neutral measure and estimate the "
        "expected payoff."
    )

    st.markdown("##### The limit of MC and quantum amplitude estimation")
    st.markdown(
        "The fundamental constraint of MC is its convergence rate. With <span class='kbd'>N</span> samples, "
        "the estimation error (standard error) shrinks as <span class='kbd'>\u221D 1/\u221AN</span>. To double "
        "precision you need 4\u00D7 the samples. For multi-asset, multi-observation ELS \u2014 especially once "
        "Greeks and risk metrics are recomputed \u2014 the cost accumulates quickly.",
        unsafe_allow_html=True,
    )
    st.markdown(
        "The core of the quantum approach is **Quantum Amplitude Estimation (QAE)**. By encoding the "
        "underlyings' probability distribution and the payoff function into the **amplitude** of an ancilla "
        "qubit, that amplitude corresponds to the expected payoff. When estimating this amplitude, QAE reduces "
        "the error as <span class='kbd'>\u221D 1/N</span> \u2014 a **quadratic speedup** in the number of "
        "samples (oracle calls).",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<span class='small'>Sources: the amplitude amplification/estimation primitive is Brassard, H\u00F8yer, "
        "Mosca, Tapp (2002). The quadratic speedup for general MC is Montanaro, <i>Proc. R. Soc. A</i> "
        "471:20150301 (2015). The application to option pricing and circuit construction is Stamatopoulos "
        "et al., <i>Quantum</i> 4:291 (2020), which explicitly treats <b>multi-asset options and "
        "path-dependent options such as barriers</b>.</span>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='cmp'>"
        "<div class='cell'><span class='eyebrow'>Classical MC</span>"
        f"<div class='big' style='color:{C['muted']}'>error \u221D 1/\u221AN</div>"
        "<div class='small'>2\u00D7 precision \u2192 4\u00D7 samples</div></div>"
        "<div class='cell'><span class='eyebrow' style='color:" + C['q2'] + "'>Quantum QAE</span>"
        f"<div class='big' style='color:{C['q']}'>error \u221D 1/N</div>"
        "<div class='small'>2\u00D7 precision \u2192 2\u00D7 queries</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # convergence log-log chart
    Ns = [20 * (1.18 ** e) for e in range(60)]
    cl = [1 / math.sqrt(N) for N in Ns]
    q = [1 / N for N in Ns]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=Ns, y=cl, name="Classical 1/\u221AN", mode="lines",
                             line=dict(color=C["muted"], width=2)))
    fig.add_trace(go.Scatter(x=Ns, y=q, name="Quantum 1/N", mode="lines",
                             line=dict(color=C["q"], width=2.6)))
    base_layout(fig, height=270, xlog=True, ylog=True)
    fig.update_xaxes(title_text="Samples / queries N")
    fig.update_yaxes(title_text="Estimation error (relative)")
    st.plotly_chart(fig, width="stretch")

    st.markdown("##### Where the extra advantage comes from for ELS")
    st.markdown(
        "**1. The autocallable is itself the benchmark.** Chakrabarti et al. (*Quantum* 5:463, 2021) use "
        "**autocallables** and TARFs as representative cases to estimate the resource threshold for quantum "
        "advantage in derivative pricing. An ELS step-down is exactly this autocallable family, so the "
        "theoretical-advantage discussion applies to it most directly."
    )
    st.markdown(
        "**2. A second quadratic gain in the Greeks.** Stamatopoulos et al. (*Quantum* 6:770, 2022) report "
        "that using **quantum gradient estimation** yields an additional quadratic gain in the **number** of "
        "sensitivities (Greeks). As a reported example, for 4 Greeks the logical clock speed needed for "
        "quantum advantage is relaxed from about 50 MHz to about 7 MHz (~7\u00D7)."
    )
    st.markdown(
        "**3. Extension to risk metrics.** The same amplitude-estimation skeleton extends to risk measures "
        "such as VaR (Woerner & Egger, *npj Quantum Information* 5, 2019). ELS risk metrics like the "
        "maturity holding loss probability and expected loss fall under the same speedup."
    )

    st.markdown("##### Honest limitations")
    st.markdown(
        "Two constraints must be recorded. First, **state preparation (loading the distribution)** can require "
        "exponentially many gates for arbitrary distributions; some preparation schemes cancel the speedup "
        "(Herbert, *Phys. Rev. E* 103:063302, 2021). To mitigate this, approximating the distribution with "
        "polynomially many gates via qGANs has been proposed (Stamatopoulos et al., 2020)."
    )
    st.markdown(
        "Second, **the resource scale is large**. For their benchmark cases, Chakrabarti et al. (2021) "
        "estimate roughly **8,000 logical qubits**, a **T-depth of 54 million**, and execution within about "
        "**1 second** \u2014 stated to be beyond current systems. Practical advantage presupposes "
        "fault-tolerant quantum computers."
    )

    st.markdown(
        "<div class='note-box'>\u26A0\uFE0F&nbsp;<div>In this tool, the <b>price, Greeks and loss-risk "
        "calculations are all done with classical Monte Carlo</b>. The \u201Cquantum sample-efficiency\u201D "
        "panel on the Pricer tab is a <b>theoretical scaling comparison</b> based on the cited complexity "
        "results (1/\u221AN vs 1/N) \u2014 it is not an actual quantum-circuit simulation.</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("##### References")
    st.markdown(
        "- G. Brassard, P. H\u00F8yer, M. Mosca, A. Tapp. *Quantum Amplitude Amplification and Estimation*. 2002.\n"
        "- A. Montanaro. *Quantum speedup of Monte Carlo methods*. Proc. R. Soc. A 471:20150301. 2015.\n"
        "- N. Stamatopoulos, D. Egger, Y. Sun, C. Zoufal, R. Iten, N. Shen, S. Woerner. "
        "*Option Pricing using Quantum Computers*. Quantum 4:291. 2020.\n"
        "- S. Woerner, D. Egger. *Quantum risk analysis*. npj Quantum Information 5. 2019.\n"
        "- S. Chakrabarti, R. Krishnakumar, G. Mazzola, N. Stamatopoulos, S. Woerner, W. Zeng. "
        "*A Threshold for Quantum Advantage in Derivative Pricing*. Quantum 5:463. 2021.\n"
        "- N. Stamatopoulos, G. Mazzola, S. Woerner, W. Zeng. *Towards Quantum Advantage in Financial "
        "Market Risk using Quantum Gradient Algorithms*. Quantum 6:770. 2022.\n"
        "- S. Herbert. *No quantum speedup with Grover\u2013Rudolph state preparation for quantum Monte Carlo "
        "integration*. Phys. Rev. E 103:063302. 2021."
    )


# ======================================================================
# PRICER TAB
# ======================================================================
DEFAULT_ASSETS = [
    {"name": "Asset 1", "S0": 100.0, "K": 100.0, "vol": 18.0, "q": 0.0},
    {"name": "Asset 2", "S0": 100.0, "K": 100.0, "vol": 22.0, "q": 0.0},
    {"name": "Asset 3", "S0": 100.0, "K": 100.0, "vol": 25.0, "q": 0.0},
    {"name": "Asset 4", "S0": 100.0, "K": 100.0, "vol": 28.0, "q": 0.0},
]


def default_corr(k):
    return [[1.0 if i == j else 0.5 for j in range(k)] for i in range(k)]


def init_state():
    ss = st.session_state
    if "n_assets" not in ss:
        ss.n_assets = 3
        ss.asset_df = pd.DataFrame(DEFAULT_ASSETS[:3])
        ss.corr_df = pd.DataFrame([[1.0, 0.55, 0.45], [0.55, 1.0, 0.6], [0.45, 0.6, 1.0]])
        ss.n_obs = 6
        ss.barriers = [90.0, 90.0, 85.0, 85.0, 80.0, 75.0]
        ss.result = None
        ss.data_label = "No data loaded \u2014 enter values below, or load the sample / a CSV."


def set_asset_count(k):
    ss = st.session_state
    ss.n_assets = k
    ss.asset_df = pd.DataFrame(DEFAULT_ASSETS[:k])
    ss.corr_df = pd.DataFrame(default_corr(k))


def apply_columns(columns, label):
    use = columns[:4]
    stt = stats_from_columns(use)
    k = len(use)
    rows = [{"name": use[i]["name"], "S0": 100.0, "K": 100.0,
             "vol": round(stt["vols"][i] * 100, 2), "q": 0.0} for i in range(k)]
    st.session_state.n_assets = k
    st.session_state.asset_df = pd.DataFrame(rows)
    st.session_state.corr_df = pd.DataFrame(
        [[round(stt["corr"][i][j], 3) for j in range(k)] for i in range(k)])
    st.session_state.data_label = label
    st.session_state.result = None


def sync_obs(k):
    ss = st.session_state
    prev = ss.barriers
    out = []
    for i in range(k):
        if i < len(prev):
            out.append(prev[i])
        else:
            out.append(round(90 - 15 * i / max(1, k - 1)))
    ss.n_obs = k
    ss.barriers = out


def metric_card(k, v, u, note, color=None):
    col = f"style='color:{color}'" if color else ""
    return (f"<div class='metric'><div class='k'>{k}</div>"
            f"<div class='v' {col}>{v}<span class='u'>{u}</span></div>"
            f"<div class='note'>{note}</div></div>")


def render_pricer():
    init_state()
    ss = st.session_state
    left, right = st.columns([0.92, 1.25], gap="large")

    # ------------------------- INPUTS -------------------------
    with left:
        st.markdown("**01 \u00B7 Underlying data**")
        src = st.radio("Data source", ["Sample (synthetic)", "Upload CSV", "Manual entry"],
                       horizontal=True, label_visibility="collapsed", key="src_radio")

        if src == "Sample (synthetic)":
            if st.button("Load sample data", width="stretch"):
                apply_columns(make_sample_columns(), "Sample data (synthetic, 504 days)")
        elif src == "Upload CSV":
            up = st.file_uploader("CSV with price (close) columns", type=["csv"],
                                  label_visibility="collapsed")
            if up is not None:
                try:
                    df = pd.read_csv(up)
                    num = df.select_dtypes(include="number")
                    cols = []
                    for cname in num.columns:
                        s = num[cname].dropna()
                        if len(s) and (s > 0).mean() > 0.8:
                            cols.append({"name": str(cname),
                                         "prices": s[s > 0].tolist()})
                    if not cols:
                        st.error("No numeric price columns found. Check that the CSV has a header row.")
                    else:
                        apply_columns(cols, f"{up.name} \u00B7 {len(cols)} column(s) detected")
                except Exception as ex:
                    st.error(f"Parse error: {ex}")

        st.caption(ss.data_label)
        st.caption("CSV must have header rows of price (close) columns. Volatility and correlation are "
                   "estimated from log returns (252 trading days/year).")

        kc = st.number_input("Number of underlyings", 1, 4, ss.n_assets, key="ncount")
        if kc != ss.n_assets:
            set_asset_count(int(kc))
            st.rerun()

        st.markdown("**02 \u00B7 Asset inputs** <span class='small'>(S0 \u00B7 strike K \u00B7 vol% \u00B7 dividend%)</span>",
                    unsafe_allow_html=True)
        asset_df = st.data_editor(
            ss.asset_df, key="asset_editor", width="stretch", hide_index=True,
            column_config={
                "name": st.column_config.TextColumn("Asset", width="medium"),
                "S0": st.column_config.NumberColumn("S0", format="%.2f"),
                "K": st.column_config.NumberColumn("K", format="%.2f"),
                "vol": st.column_config.NumberColumn("Vol %", format="%.2f"),
                "q": st.column_config.NumberColumn("Div %", format="%.2f"),
            },
        )

        st.markdown("**03 \u00B7 Correlation matrix**")
        corr_df = st.data_editor(ss.corr_df, key="corr_editor",
                                 width="stretch", hide_index=True)

        st.markdown("**04 \u00B7 ELS terms**")
        c1, c2 = st.columns(2)
        notional = c1.number_input("Notional", 1.0, 1e9, 100.0, step=10.0)
        T = c2.number_input("Maturity (years)", 0.25, 10.0, 3.0, step=0.25)
        c3, c4 = st.columns(2)
        n_obs = c3.number_input("Observations", 1, 24, ss.n_obs, step=1)
        if n_obs != ss.n_obs:
            sync_obs(int(n_obs))
            st.rerun()
        coupon = c4.number_input("Coupon (% p.a.)", 0.0, 50.0, 8.0, step=0.5)
        c5, c6 = st.columns(2)
        r = c5.number_input("Risk-free rate (%)", 0.0, 20.0, 3.5, step=0.1)
        ki = c6.number_input("Knock-in barrier (%)", 0.0, 100.0, 50.0, step=5.0)

        st.markdown("**Step-down barriers (%)** <span class='small'>autocall / maturity-redemption level per observation</span>",
                    unsafe_allow_html=True)
        bdf = pd.DataFrame({"Obs": [f"#{i+1}" for i in range(int(n_obs))],
                            "Barrier %": ss.barriers[:int(n_obs)]})
        bdf_e = st.data_editor(bdf, key="bar_editor", width="stretch",
                               hide_index=True, disabled=["Obs"])
        ss.barriers = bdf_e["Barrier %"].tolist()

        st.markdown("**05 \u00B7 Simulation**")
        n_paths = st.slider("Paths", 4000, 60000, 12000, step=2000)
        freq = st.selectbox("Monitoring frequency (steps/year)", [52, 126, 252], index=0,
                            format_func=lambda x: {52: "Weekly (52)", 126: "Semi-daily (126)", 252: "Daily (252)"}[x])
        do_greeks = st.checkbox("Compute Greeks (bump-revalue, slower)", value=True)

        run = st.button("\u25B6  Run", type="primary", width="stretch")

    # ------------------------- RUN -------------------------
    if run:
        try:
            assets = [{"name": str(row["name"]), "S0": float(row["S0"]),
                       "K": float(row["K"]), "vol": float(row["vol"]) / 100.0,
                       "q": float(row["q"]) / 100.0}
                      for _, row in asset_df.iterrows()]
            corr = corr_df.values.astype(float).tolist()
            m = int(n_obs)
            obs_times = [round(T * i / m, 6) for i in range(1, m + 1)]
            barriers = [float(b) / 100.0 for b in ss.barriers[:m]]
            cfg = dict(assets=assets, corr=corr, r=r / 100.0, T=T,
                       obsTimes=obs_times, obsBarriers=barriers, kiBarrier=ki / 100.0,
                       notional=notional, couponRate=coupon / 100.0,
                       stepsPerYear=freq, nPaths=int(n_paths), seed=SEED)

            with st.spinner("Running Monte Carlo simulation\u2026"):
                base = simulate_els(cfg)
                greeks = None
                if do_greeks:
                    gcfg = dict(cfg); gcfg["nPaths"] = min(int(n_paths), 10000)
                    gbase = simulate_els(gcfg)
                    greeks = compute_greeks(gcfg, gbase["pv0"])
                sp = sample_paths(cfg, 28)
                qp = quantum_panel(int(n_paths), base["se"])

            ss.result = dict(base=base, greeks=greeks, sp=sp, qp=qp, m=m,
                             coupon=coupon, names=[a["name"] for a in assets],
                             N0=int(n_paths), se0=base["se"])
        except Exception as ex:
            ss.result = None
            right.error(f"Computation error: {ex}")

    # ------------------------- RESULTS -------------------------
    with right:
        res = ss.result
        if res is None:
            st.info("Load the sample data or upload a CSV on the left, set the ELS terms, then press **Run**. "
                    "You'll get the price (PV), fair coupon, maturity loss risk, outcome distribution, Greeks, "
                    "and the quantum sample-efficiency comparison.")
            return
        b = res["base"]; m = res["m"]

        cards = "".join([
            metric_card("Fair value PV", f2(b["pvPct"]), "% of par", f"at input coupon {res['coupon']}%"),
            metric_card("Fair coupon (par)", f2(b["fairPct"]), "% p.a.", "coupon that sets PV = par", C["q"]),
            metric_card("Maturity loss prob.", f2(b["pLoss"] * 100), "%", "share of payoff < par paths",
                        C["loss"] if b["pLoss"] > 0.1 else None),
            metric_card("Expected loss", f2(b["eLoss"] * 100), "% of par", "avg loss across all paths", C["loss"]),
            metric_card("Expected ann. return", f2(b["eAnn"] * 100), "% p.a.", "continuously compounded",
                        C["gain"] if b["eAnn"] >= 0 else C["loss"]),
            metric_card("Expected holding", f2(b["eHold"]), "yr", "avg redemption time"),
        ])
        st.markdown(f"<div class='metrics'>{cards}</div>", unsafe_allow_html=True)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # ---- worst-of scope chart ----
        st.markdown("**Worst-of paths (28 samples) \u00B7 barrier / knock-in overlay**")
        sp = res["sp"]
        fig = go.Figure()
        for i, series in enumerate(sp["paths"]):
            loss = sp["meta"][i]["loss"]
            fig.add_trace(go.Scatter(
                x=sp["times"], y=series, mode="lines", showlegend=False,
                line=dict(color=(C["loss"] if loss else C["q2"]), width=1),
                opacity=0.55, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=sp["times"], y=sp["barrier"], name="Autocall / maturity barrier",
                                 mode="lines", line=dict(color=C["warn"], width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=sp["times"], y=sp["ki"], name="Knock-in barrier",
                                 mode="lines", line=dict(color=C["loss"], width=2, dash="dash")))
        base_layout(fig, height=300)
        fig.update_xaxes(title_text="Time (years)")
        fig.update_yaxes(title_text="Worst-of performance (%)")
        st.plotly_chart(fig, width="stretch")

        # ---- outcome distribution + return histogram ----
        cc1, cc2 = st.columns(2)
        labels = [f"Autocall #{k+1}" for k in range(m - 1)] + ["Maturity redeem", "Maturity loss"]
        colors = [C["q2"]] * (m - 1) + [C["gain"], C["loss"]]
        probs = [p * 100 for p in b["outcomes"]]
        fo = go.Figure(go.Bar(x=labels, y=probs, marker_color=colors,
                              text=[f"{p:.1f}" for p in probs], textposition="outside"))
        base_layout(fo, height=270)
        fo.update_yaxes(title_text="Probability (%)")
        cc1.markdown("**Outcome distribution**")
        cc1.plotly_chart(fo, width="stretch")

        rets = res["base"]["rets"] * 100.0
        lo = min(rets.min(), -100 + 1e-6); hi = max(rets.max(), 1.0)
        nb = 44
        counts, edges = np.histogram(rets, bins=nb, range=(lo, hi))
        centers = (edges[:-1] + edges[1:]) / 2
        pct = counts / len(rets) * 100
        hcolors = [C["loss"] if cdr < 0 else C["q2"] for cdr in centers]
        fh = go.Figure(go.Bar(x=centers, y=pct, marker_color=hcolors, width=(hi - lo) / nb * 0.9))
        fh.add_vline(x=0, line=dict(color=C["faint"], dash="dash"))
        base_layout(fh, height=270)
        fh.update_xaxes(title_text="Total return (%)")
        fh.update_yaxes(title_text="Share of paths (%)")
        cc2.markdown("**Total-return distribution**")
        cc2.plotly_chart(fh, width="stretch")

        # ---- Greeks ----
        if res["greeks"]:
            g = res["greeks"]
            st.markdown("**Greeks (bump-revalue, common random numbers)** "
                        "<span class='small'>\u00B7 on PV \u00B7 units = % of par</span>", unsafe_allow_html=True)
            rows = ""
            for i, nm in enumerate(res["names"]):
                rows += (f"<tr><td class='lbl'>{nm}</td>"
                         f"<td style='color:{C['gain']}'>{f4(g['delta'][i])}</td>"
                         f"<td style='color:{C['muted']}'>{f4(g['gamma'][i])}</td>"
                         f"<td style='color:{C['loss']}'>{f4(g['vega'][i])}</td></tr>")
            rho_col = C["gain"] if g["rho"] >= 0 else C["loss"]
            st.markdown(
                "<table class='qt'><thead><tr><th>Asset</th><th>\u0394 Delta (+1% spot)</th>"
                "<th>\u0393 Gamma (per 1%\u00B2)</th><th>\u03BD Vega (+1 vol pt)</th></tr></thead>"
                f"<tbody>{rows}"
                f"<tr><td class='lbl'>Rho (+10bp rate)</td>"
                f"<td colspan='3' style='text-align:left;color:{rho_col}'>{f4(g['rho'])} % of par</td></tr>"
                "</tbody></table>", unsafe_allow_html=True)
            st.caption("Investor view: PV rises as spot rises (\u0394>0), PV falls as volatility rises "
                       "(\u03BD<0) \u2014 effectively a short down-and-in put position.")

        # ---- Quantum sample-efficiency panel ----
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        with st.container():
            st.markdown(
                f"<div class='q-card'><span class='eyebrow' style='color:{C['q']};font-size:12px'>"
                "Quantum sample-efficiency comparison (theoretical scaling)</span>"
                f"<div class='small' style='margin-top:2px'>normalized to current MC standard error "
                f"{res['se0']:.3f}% @ {bigN(res['N0'])} paths</div></div>",
                unsafe_allow_html=True)

            qp = res["qp"]
            Ns = [d["N"] for d in qp["qline"]]
            cl = [d["cl"] for d in qp["qline"]]
            qq = [d["q"] for d in qp["qline"]]
            fq = go.Figure()
            fq.add_trace(go.Scatter(x=Ns, y=cl, name="Classical 1/\u221AN", mode="lines",
                                    line=dict(color=C["muted"], width=2)))
            fq.add_trace(go.Scatter(x=Ns, y=qq, name="Quantum 1/N", mode="lines",
                                    line=dict(color=C["q"], width=2.6)))
            base_layout(fq, height=260, xlog=True, ylog=True)
            fq.update_xaxes(title_text="Samples / queries")
            fq.update_yaxes(title_text="Error (% par)")
            st.plotly_chart(fq, width="stretch")

            st.markdown("<div class='eyebrow' style='margin:2px 0 6px'>"
                        "Samples / queries needed to reach a target error</div>", unsafe_allow_html=True)
            trows = ""
            for t in qp["targets"]:
                ratio = t["cl"] / t["q"] if t["q"] else float("nan")
                rtxt = f"{ratio:.0f}\u00D7" if np.isfinite(ratio) and ratio >= 1 else "\u2013"
                trows += (f"<tr><td class='lbl'>{t['bp']} bp ({t['bp']/100:.2f}%)</td>"
                          f"<td style='color:{C['muted']}'>{bigN(t['cl'])}</td>"
                          f"<td style='color:{C['q']}'>{bigN(t['q'])}</td>"
                          f"<td>{rtxt}</td></tr>")
            st.markdown(
                "<table class='qt'><thead><tr><th>Target error</th><th>Classical MC (\u221D1/\u03B5\u00B2)</th>"
                "<th>Quantum QAE (\u221D1/\u03B5)</th><th>Ratio</th></tr></thead>"
                f"<tbody>{trows}</tbody></table>", unsafe_allow_html=True)

            st.markdown(
                "<div class='note-box' style='margin-top:12px'>\u26A0\uFE0F&nbsp;<div>The table and chart above "
                "are <b>not</b> an actual quantum-circuit run. They are a <b>theoretical comparison "
                "extrapolated from the current classical-MC standard error</b>, following the cited complexity "
                "results (classical 1/\u221AN vs quantum amplitude estimation 1/N). Real quantum advantage "
                "requires fault-tolerant hardware (see the Theory tab).</div></div>", unsafe_allow_html=True)


# ======================================================================
tab_theory, tab_pricer = st.tabs(["\U0001F4D8 Theory", "\U0001F4CA Pricer"])
with tab_theory:
    render_theory()
with tab_pricer:
    render_pricer()
