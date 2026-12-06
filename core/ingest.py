"""Parse the Angel One mutual-fund holdings Excel."""
import pandas as pd

COLS = ["fund", "isin", "category", "sub_category", "folio", "source", "units",
        "invested", "value", "avg_nav", "nav", "pnl", "pnl_pct"]


def load_mf_holdings(file) -> pd.DataFrame:
    raw = pd.read_excel(file, header=None)
    h = raw.index[raw[0].astype(str).str.strip() == "Fund Name"][0]
    d = raw.iloc[h + 1:, :13].copy()
    d.columns = COLS
    d = d[d["isin"].notna()].copy()
    for c in COLS[6:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["weight"] = d["value"] / d["value"].sum()
    return d.reset_index(drop=True)
