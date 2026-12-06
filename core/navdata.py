"""Free NAV data: AMFI (ISIN -> scheme code) and mfapi.in (NAV history)."""
import pandas as pd, requests

AMFI = "https://www.amfiindia.com/spages/NAVAll.txt"
BENCH_ISIN = "INF789F01XA0"  # UTI Nifty 50 Index Fund, used as Nifty 50 proxy


def isin_map() -> dict:
    m = {}
    for line in requests.get(AMFI, timeout=60).text.splitlines():
        p = line.split(";")
        if len(p) >= 6 and p[0].strip().isdigit():
            for i in (p[1].strip(), p[2].strip()):
                if len(i) == 12:
                    m[i] = p[0].strip()
    return m


def nav_history(code: str) -> pd.Series:
    j = requests.get(f"https://api.mfapi.in/mf/{code}", timeout=60).json()
    df = pd.DataFrame(j["data"])
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
    return df.set_index("date")["nav"].astype(float).sort_index()


def fetch_navs(isins):
    """Returns (DataFrame of NAVs by ISIN, list of ISINs not found)."""
    m, series, missing = isin_map(), {}, []
    for i in list(dict.fromkeys(list(isins) + [BENCH_ISIN])):
        try:
            series[i] = nav_history(m[i])
        except Exception:
            missing.append(i)
    return pd.DataFrame(series).sort_index().ffill(), missing
