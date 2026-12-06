"""Scenario projections (block-bootstrap Monte Carlo) and a walk-forward backtest."""
import numpy as np, pandas as pd


def monte_carlo(rets: pd.Series, start_value: float, years=(2, 3, 4), n=4000,
                block=21, haircut=0.02, seed=7):
    """Resample 21-day blocks of historical returns. `haircut` (per year) is subtracted
    so the future isn't assumed to repeat a strong past."""
    r = rets.values - haircut / 252
    days = max(years) * 252
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(days / block))
    st = rng.integers(0, len(r) - block, (n, nb))
    idx = (st[:, :, None] + np.arange(block)).reshape(n, -1)[:, :days]
    paths = np.cumprod(1 + r[idx], axis=1) * start_value
    res = {}
    for y in years:
        v = paths[:, y * 252 - 1]
        p10, p50, p90 = np.percentile(v, [10, 50, 90])
        res[y] = {"pessimistic": p10, "moderate": p50, "optimistic": p90,
                  "cagr_pess": (p10 / start_value) ** (1 / y) - 1,
                  "cagr_mod": (p50 / start_value) ** (1 / y) - 1,
                  "cagr_opt": (p90 / start_value) ** (1 / y) - 1,
                  "prob_loss": float((v < start_value).mean())}
    return res, paths


def backtest(s: pd.Series, horizon=252, min_hist=756, step=21):
    """At each origin, forecast NAV `horizon` days ahead using only past data."""
    s = s.dropna()
    rows = []
    for i in range(min_hist, len(s) - horizon, step):
        p0 = s.iloc[i]
        trail = (p0 / s.iloc[i - min_hist]) ** (252 / min_hist)
        rows.append({"date": s.index[i], "p0": p0, "actual": s.iloc[i + horizon],
                     "Naive (no change)": p0, "Trailing 3y drift": p0 * trail,
                     "Fixed 10%/yr": p0 * 1.10})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, pd.DataFrame()
    m = {}
    for k in ["Naive (no change)", "Trailing 3y drift", "Fixed 10%/yr"]:
        e = df[k] - df["actual"]
        m[k] = {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                "MAPE %": (e.abs() / df["actual"]).mean() * 100,
                "Directional acc %": np.nan if k.startswith("Naive") else
                (np.sign(df[k] - df["p0"]) == np.sign(df["actual"] - df["p0"])).mean() * 100}
    return df, pd.DataFrame(m).T
