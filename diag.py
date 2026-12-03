"""
Diagnostic: does sentiment relate to FUTURE volatility, and is the sign stable across periods?

Run:  python diag.py
Needs: data/macro_market.csv, data/sentiment_daily.csv, results/risk_scores.csv (from train.py)
Output: results/sentiment_diagnostic.csv  (Spearman correlations per period)
"""
import pandas as pd

from train import TRAIN_END, VAL_END, macro_features, sentiment_features

df = pd.read_csv("data/macro_market.csv", parse_dates=["date"], index_col="date")
fvol = pd.read_csv("results/risk_scores.csv", parse_dates=["date"], index_col="date")["future_vol"]

X = pd.concat([macro_features(df)[["vix", "rv20"]],
               sentiment_features("data/sentiment_daily.csv", df.index)], axis=1)
X["future_vol"] = fvol
idx = X.index
periods = {"train (to 2017)": idx <= TRAIN_END,
           "validation (2018-2020)": (idx > TRAIN_END) & (idx <= VAL_END),
           "test (2021-2023)": idx > VAL_END}

rows = []
for feat in ["sent_mean", "sent_mean5", "sent_mean20", "sent_chg5", "neg_share5", "sent_std5", "vix", "rv20"]:
    row = {"feature": feat}
    for name, m in periods.items():
        d = X.loc[m, [feat, "future_vol"]].dropna()
        row[name] = round(d[feat].corr(d["future_vol"], method="spearman"), 3)
    rows.append(row)
out = pd.DataFrame(rows).set_index("feature")
out.to_csv("results/sentiment_diagnostic.csv")
print("Spearman correlation with next-20-day realised volatility")
print(out.to_string())
