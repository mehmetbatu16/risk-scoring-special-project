"""
Step 2: score news headlines with FinBERT and aggregate them per day.

Run:   python sentiment.py "C:\\data\\nasdaq_exteral_data.csv"
Quick test on a small part of the file first:
       python sentiment.py "C:\\data\\nasdaq_exteral_data.csv" --max-rows 200000

Output: data/sentiment_daily.csv  (date, sent_mean, sent_std, neg_share, n_news)
        data/news_scored.csv      (the sampled headlines with their scores)
"""
import argparse
import os

import numpy as np
import pandas as pd

START, END = "2010-01-01", "2023-12-31"
MAX_PER_DAY = 40          # headlines sampled per day (keeps the run short)
CHUNK = 500_000
SEED = 42


def detect_columns(path: str):
    cols = list(pd.read_csv(path, nrows=0).columns)
    low = {c: c.lower() for c in cols}
    date_col = next((c for c in cols if "date" in low[c]), None)
    title_col = next((c for c in cols if "title" in low[c] or "headline" in low[c]), None)
    if date_col is None or title_col is None:
        raise SystemExit(f"Could not find date/title columns. Columns are: {cols}")
    return date_col, title_col


def load_sample(path: str, max_rows=None) -> pd.DataFrame:
    date_col, title_col = detect_columns(path)
    print(f"Using columns: date='{date_col}', title='{title_col}'", flush=True)
    kept, seen = [], 0
    for chunk in pd.read_csv(path, usecols=[date_col, title_col], chunksize=CHUNK,
                             nrows=max_rows, on_bad_lines="skip"):
        seen += len(chunk)
        chunk.columns = ["date", "title"]
        d = pd.to_datetime(chunk["date"], errors="coerce", utc=True).dt.tz_convert(None)
        chunk["day"] = d.dt.normalize()
        chunk = chunk.dropna(subset=["day", "title"])
        chunk = chunk[(chunk["day"] >= START) & (chunk["day"] <= END)]
        chunk["title"] = chunk["title"].astype(str).str.strip()
        chunk = chunk[chunk["title"].str.len() > 10].drop_duplicates(subset=["day", "title"])
        # keep at most MAX_PER_DAY random headlines per day from this chunk
        chunk = chunk.sample(frac=1, random_state=SEED).groupby("day").head(MAX_PER_DAY)
        kept.append(chunk[["day", "title"]])
        print(f"  read {seen:,} rows, kept {sum(len(k) for k in kept):,}", flush=True)
    df = pd.concat(kept, ignore_index=True)
    df = df.drop_duplicates(subset=["day", "title"])
    df = df.sample(frac=1, random_state=SEED).groupby("day").head(MAX_PER_DAY)
    return df.sort_values("day").reset_index(drop=True)


def score_headlines(titles, batch_size=128):
    """FinBERT -> (p_positive, p_negative, p_neutral) for each headline."""
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"FinBERT on {device}", flush=True)
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(device).eval()
    if device == "cuda":
        model = model.half()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    order = {v: k for k, v in id2label.items()}          # label name -> index
    out = np.zeros((len(titles), 3), dtype=np.float32)
    with torch.no_grad():
        for i in tqdm(range(0, len(titles), batch_size)):
            batch = list(titles[i:i + batch_size])
            enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            probs = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
            out[i:i + len(batch)] = probs[:, [order["positive"], order["negative"], order["neutral"]]]
    return out


def aggregate(df: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    df = df.copy()
    df["p_pos"], df["p_neg"], df["p_neu"] = probs[:, 0], probs[:, 1], probs[:, 2]
    df["score"] = df["p_pos"] - df["p_neg"]
    df["is_neg"] = (df["p_neg"] > df[["p_pos", "p_neu"]].max(axis=1)).astype(float)
    g = df.groupby("day")
    daily = pd.DataFrame({"sent_mean": g["score"].mean(), "sent_std": g["score"].std().fillna(0.0),
                          "neg_share": g["is_neg"].mean(), "n_news": g.size()})
    daily.index.name = "date"
    return daily


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("news_csv")
    ap.add_argument("--max-rows", type=int, default=None)
    a = ap.parse_args()

    df = load_sample(a.news_csv, a.max_rows)
    print(f"\n{len(df):,} headlines over {df['day'].nunique():,} days "
          f"({df['day'].min().date()} -> {df['day'].max().date()})", flush=True)
    probs = score_headlines(df["title"].tolist())
    daily = aggregate(df, probs)
    os.makedirs("data", exist_ok=True)
    daily.to_csv("data/sentiment_daily.csv")
    scored = df.assign(p_pos=probs[:, 0], p_neg=probs[:, 1], p_neu=probs[:, 2])
    scored.to_csv("data/news_scored.csv", index=False)
    print(daily.describe().round(3))
    print("\nSaved data/sentiment_daily.csv and data/news_scored.csv")


if __name__ == "__main__":
    main()
