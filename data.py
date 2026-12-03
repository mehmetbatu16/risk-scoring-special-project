"""
Step 1: download macro + market data and merge them into one daily table.

Run:  python data.py
Output: data/macro_market.csv

Manual fallback: download each FRED CSV in your browser into data/fred/<SERIES>.csv.
"""
import io
import os

import pandas as pd
import requests
import yfinance as yf

START, END = "2009-01-01", "2023-12-31"

# FRED series id -> (column name, frequency)
FRED = {
    "VIXCLS":       ("vix",           "daily"),
    "T10Y2Y":       ("yield_curve",   "daily"),
    "BAA10Y":       ("credit_spread", "daily"),
    "FEDFUNDS":     ("fed_funds",     "monthly"),
    "CPIAUCSL":     ("cpi",           "monthly"),
    "UNRATE":       ("unemployment",  "monthly"),
}

CSV_URLS = [
    "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}",
    "https://fred.stlouisfed.org/graphdata/fredgraph.csv?id={sid}",
]
API_URL = ("https://api.stlouisfed.org/fred/series/observations?series_id={sid}"
           "&api_key={key}&file_type=json&observation_start={s}&observation_end={e}")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
TIMEOUT = (10, 40)  # connect, read (seconds)


def parse_fred_csv(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text), na_values=["."])
    dates = pd.to_datetime(df.iloc[:, 0])
    return pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=dates)


def parse_fred_json(payload: dict) -> pd.Series:
    obs = payload["observations"]
    dates = pd.to_datetime([o["date"] for o in obs])
    vals = pd.to_numeric([o["value"] for o in obs], errors="coerce")
    return pd.Series(vals, index=dates)


def fetch_fred(series_id: str) -> pd.Series:
    # A file you downloaded manually in the browser always wins.
    local = os.path.join("data", "fred", f"{series_id}.csv")
    if os.path.exists(local):
        print(f"  using local file {local}", flush=True)
        with open(local, "r", encoding="utf-8") as f:
            return parse_fred_csv(f.read())
    errors = []
    key = os.environ.get("FRED_API_KEY")
    if key:
        url = API_URL.format(sid=series_id, key=key, s=START, e=END)
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            return parse_fred_json(r.json())
        except Exception as e:
            errors.append(f"API -> {type(e).__name__}: {e}")
    for tpl in CSV_URLS:
        url = tpl.format(sid=series_id)
        for attempt in (1, 2):
            try:
                r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
                r.raise_for_status()
                return parse_fred_csv(r.text)
            except Exception as e:
                errors.append(f"{url} (try {attempt}) -> {type(e).__name__}: {e}")
    raise RuntimeError(f"FRED {series_id} failed:\n  " + "\n  ".join(errors))


def yf_close(ticker: str) -> pd.Series:
    px = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if isinstance(px.columns, pd.MultiIndex):
        px.columns = px.columns.get_level_values(0)
    s = px["Close"].copy()
    s.index = pd.to_datetime(s.index)
    return s


def yf_fallback(col: str):
    """Market-based stand-ins used only if FRED is unreachable."""
    if col == "vix":
        return yf_close("^VIX")
    if col == "yield_curve":          # 10Y minus 3M Treasury yield (proxy for 10Y-2Y)
        return yf_close("^TNX") - yf_close("^IRX")
    return None


def main():
    market = yf_close("^GSPC").rename("sp500").to_frame()

    series, used_fallback, missing = [], [], []
    for sid, (name, freq) in FRED.items():
        print(f"Downloading FRED {sid} ...", flush=True)
        try:
            s = fetch_fred(sid).rename(name).loc[START:END]
            print(f"  coverage: {s.dropna().index.min().date()} -> {s.dropna().index.max().date()}", flush=True)
            if freq == "monthly":
                # Monthly data is published with a delay -> shift 30 days so a
                # day's row only contains information that was already public.
                s.index = s.index + pd.Timedelta(days=30)
            series.append(s)
        except Exception as e:
            print(f"  FRED failed for {sid}:\n  {e}\n", flush=True)
            fb = yf_fallback(name) if freq == "daily" else None
            if fb is not None:
                print(f"  -> using yfinance proxy for {name}", flush=True)
                series.append(fb.rename(name))
                used_fallback.append(name)
            else:
                missing.append(name)

    df = market.join(pd.concat(series, axis=1), how="left").sort_index().ffill()
    if "cpi" in df.columns:
        df["cpi_yoy"] = df["cpi"].pct_change(252) * 100
        df = df.drop(columns=["cpi"])
    df = df.dropna()
    df.index.name = "date"
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/macro_market.csv")

    print(df.tail())
    print(f"\nSaved {len(df)} rows, {df.index.min().date()} -> {df.index.max().date()}")
    print("Columns:", list(df.columns))
    if used_fallback:
        print("WARNING: yfinance proxies used for:", used_fallback)
    if missing:
        print("WARNING: could not get these series at all:", missing)


if __name__ == "__main__":
    main()