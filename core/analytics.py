"""Return, risk and concentration metrics."""
import numpy as np, pandas as pd

RF = 0.065  # assumed risk-free rate (India ~ 6.5%)


def cagr(s: pd.Series) -> float:
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    return (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1 if yrs > 0.5 else np.nan


def fund_stats(navs: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for c in navs:
        s = navs[c].dropna()
        r = s.pct_change().dropna()
        vol, ann = r.std() * np.sqrt(252), r.mean() * 252
        down = r[r < 0].std() * np.sqrt(252)
        o = {"history_yrs": (s.index[-1] - s.index[0]).days / 365.25}
        for y in (1, 3, 5):
            cut = s.index[-1] - pd.DateOffset(years=y)
            o[f"{y}y CAGR"] = cagr(s[s.index >= cut]) if s.index[0] <= cut else np.nan
        o.update(volatility=vol, max_drawdown=(s / s.cummax() - 1).min(),
                 sharpe=(ann - RF) / vol, sortino=(ann - RF) / down)
        rows[c] = o
    return pd.DataFrame(rows).T


def portfolio_returns(navs: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Daily returns of today's holdings, weights re-normalised over funds with data that day."""
    r = navs.pct_change()
    w = pd.DataFrame(np.tile(weights[navs.columns].values, (len(r), 1)),
                     index=r.index, columns=r.columns).where(r.notna())
    w = w.div(w.sum(axis=1), axis=0)
    out = (r.fillna(0) * w).sum(axis=1)
    return out[r.notna().any(axis=1)].iloc[1:]


def concentration(weights: pd.Series) -> dict:
    hhi = float((weights ** 2).sum())
    return {"top3_weight": float(weights.nlargest(3).sum()),
            "effective_funds": 1 / hhi, "hhi": hhi}
