import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from core import ingest, navdata, analytics as an, forecast as fc

st.set_page_config("Personal Investment Intelligence", layout="wide")
st.title("📈 Personal Investment Intelligence")
up = st.sidebar.file_uploader("Angel One MF holdings (.xlsx)", type="xlsx")
haircut = st.sidebar.slider("Return haircut vs history (% / yr)", 0.0, 8.0, 2.0, 0.5) / 100
run = st.sidebar.button("Run Analysis", type="primary")
inr = lambda x: f"₹{x:,.0f}"


@st.cache_data(show_spinner=False, ttl=86400)
def load_navs(isins):
    return navdata.fetch_navs(isins)


if run and up:
    h = ingest.load_mf_holdings(up)
    with st.spinner("Fetching NAV history from AMFI / mfapi.in…"):
        navs, missing = load_navs(tuple(h["isin"]))
    st.session_state.update(h=h, navs=navs, missing=missing)
if "h" not in st.session_state:
    st.info("Upload your Angel One mutual-fund Excel and click **Run Analysis**.")
    st.stop()

h, navs, missing = st.session_state.h, st.session_state.navs, st.session_state.missing
if missing:
    st.warning(f"NAV history not found for: {', '.join(missing)}")
short = h.set_index("isin")["fund"].str.replace(r"\s*\(.*\)", "", regex=True)
w = h.set_index("isin")["weight"]
have = [i for i in h["isin"] if i in navs.columns]
fnav = navs[have]
tabs = st.tabs(["Summary", "Funds", "Risk & Diversification", "Forecast", "Backtest"])

with tabs[0]:
    inv, val = h["invested"].sum(), h["value"].sum()
    c = st.columns(4)
    c[0].metric("Invested", inr(inv)); c[1].metric("Current value", inr(val))
    c[2].metric("Unrealised P&L", inr(val - inv), f"{(val / inv - 1) * 100:.2f}%")
    c[3].metric("Funds", len(h))
    a, b = st.columns(2)
    a.plotly_chart(px.pie(h, names="sub_category", values="value", hole=.45,
                          title="Allocation by sub-category"), use_container_width=True)
    b.plotly_chart(px.bar(h.sort_values("pnl_pct"), x="pnl_pct", y="fund", orientation="h",
                          title="Unrealised return % by fund"), use_container_width=True)
    st.caption("Snapshot has no purchase dates, so XIRR / since-2018 growth needs a transaction "
               "history (CAMS+KFintech CAS or Angel One order history).")

with tabs[1]:
    st.subheader("Return and risk (from full NAV history)")
    s = an.fund_stats(fnav).rename(index=short)
    st.dataframe(s.style.format({"history_yrs": "{:.1f}", "1y CAGR": "{:.1%}", "3y CAGR": "{:.1%}",
                                 "5y CAGR": "{:.1%}", "volatility": "{:.1%}", "max_drawdown": "{:.1%}",
                                 "sharpe": "{:.2f}", "sortino": "{:.2f}"}), use_container_width=True)
    pick = st.multiselect("Compare growth of ₹100", have, default=have[:4], format_func=short.get)
    if pick:
        d = fnav[pick].dropna(); d = d / d.iloc[0] * 100
        st.plotly_chart(px.line(d.rename(columns=short), title="Growth of ₹100 (common window)"),
                        use_container_width=True)

with tabs[2]:
    k = an.concentration(w)
    c = st.columns(3)
    c[0].metric("Top-3 funds", f"{k['top3_weight']:.0%}"); c[1].metric("Effective # of funds", f"{k['effective_funds']:.1f}")
    c[2].metric("Listed funds", len(h))
    corr = fnav.pct_change().corr().rename(index=short, columns=short)
    st.plotly_chart(px.imshow(corr, zmin=0, zmax=1, color_continuous_scale="Blues",
                              title="Daily-return correlation (high = overlapping behaviour)"),
                    use_container_width=True)
    pr = an.portfolio_returns(fnav, w)
    cum = (1 + pr).cumprod()
    st.plotly_chart(px.area(cum / cum.cummax() - 1, title="Drawdown of today's holdings (hypothetical)"),
                    use_container_width=True)

with tabs[3]:
    pr = an.portfolio_returns(fnav, w)
    res, paths = fc.monte_carlo(pr, h["value"].sum(), haircut=haircut)
    t = pd.DataFrame(res).T
    st.subheader("Portfolio scenarios")
    st.dataframe(t.style.format({"pessimistic": "₹{:,.0f}", "moderate": "₹{:,.0f}", "optimistic": "₹{:,.0f}",
                                 "cagr_pess": "{:.1%}", "cagr_mod": "{:.1%}", "cagr_opt": "{:.1%}",
                                 "prob_loss": "{:.0%}"}), use_container_width=True)
    x = pd.bdate_range(pd.Timestamp.today(), periods=paths.shape[1])
    q = np.percentile(paths, [10, 50, 90], axis=0)
    f = go.Figure()
    for lab, row in zip(["Pessimistic (P10)", "Moderate (P50)", "Optimistic (P90)"], q):
        f.add_scatter(x=x[::5], y=row[::5], name=lab)
    st.plotly_chart(f.update_layout(title="Projected portfolio value"), use_container_width=True)
    st.caption("Bootstrapped from past returns, minus the haircut. A range of plausible outcomes, "
               "not a prediction; real returns can fall outside P10–P90.")
    yr = st.selectbox("Per-fund horizon (years)", [2, 3, 4], index=1)
    rows = []
    for i in have:
        r = navs[i].pct_change().dropna()
        if len(r) > 504:
            rr, _ = fc.monte_carlo(r, float(h.set_index("isin").loc[i, "value"]), (yr,), n=1500, haircut=haircut)
            rows.append({"fund": short[i], "now": h.set_index("isin").loc[i, "value"],
                         **{k2: v for k2, v in rr[yr].items() if k2 in ("pessimistic", "moderate", "optimistic")}})
    if rows:
        pf = pd.DataFrame(rows); pf["gain_moderate"] = pf["moderate"] - pf["now"]
        pf["share_of_growth"] = pf["gain_moderate"] / pf["gain_moderate"].sum()
        st.dataframe(pf.style.format({c2: "₹{:,.0f}" for c2 in ["now", "pessimistic", "moderate", "optimistic", "gain_moderate"]}
                                     | {"share_of_growth": "{:.0%}"}), use_container_width=True)

with tabs[4]:
    st.write("Walk-forward test: at each past date, forecast the NAV 1 year ahead using only data "
             "available then. A model is only useful if it beats the naive baseline.")
    fid = st.selectbox("Fund", have, format_func=short.get)
    df, met = fc.backtest(navs[fid])
    if met.empty:
        st.info("Not enough history (needs ~4+ years).")
    else:
        st.dataframe(met.style.format("{:.2f}"), use_container_width=True)
        st.plotly_chart(px.line(df, x="date", y=["actual", "Naive (no change)", "Trailing 3y drift"],
                                title="Actual NAV 1y later vs forecasts"), use_container_width=True)
