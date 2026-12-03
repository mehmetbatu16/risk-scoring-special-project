"""
Step 3: build features, label future risk, train models, evaluate, save results.

Run:  python train.py
Needs:  data/macro_market.csv                (from data.py)
Optional: data/sentiment_daily.csv           (from sentiment.py) -> enables the
          sentiment-only and combined models (the ablation study).

Outputs (folder results/):
  metrics.json, metrics_table.csv, risk_scores.csv, model.joblib,
  fig_*.png  (figures used in the report)
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

H = 20                       # prediction horizon in trading days
TRAIN_END = "2017-12-31"     # train: start -> 2017
VAL_END = "2020-12-31"       # validation: 2018-2020, test: 2021-2023
SEED = 42
MACRO_COLS = ["vix", "yield_curve", "credit_spread", "fed_funds", "unemployment", "cpi_yoy"]
OUT = "results"
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------- features
def macro_features(df: pd.DataFrame) -> pd.DataFrame:
    logp = np.log(df["sp500"])
    r = logp.diff()
    f = df[MACRO_COLS].copy()
    f["vix_chg5"] = df["vix"].diff(5)
    f["credit_chg20"] = df["credit_spread"].diff(20)
    f["ret20"] = logp.diff(20)
    f["rv20"] = r.rolling(20).std() * np.sqrt(252)          # past realised volatility
    f["drawdown"] = df["sp500"] / df["sp500"].rolling(252, min_periods=60).max() - 1
    return f


def sentiment_features(path: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    s = pd.read_csv(path, parse_dates=["date"], index_col="date").sort_index()
    s = s.reindex(index)                                     # align to trading days
    # shift(1): a day's features only use news published BEFORE that day (no leakage)
    m = s["sent_mean"].shift(1)
    neg = s["neg_share"].shift(1)
    sd = s["sent_std"].shift(1)
    f = pd.DataFrame(index=index)
    f["sent_mean"] = m
    f["sent_mean5"] = m.rolling(5, min_periods=2).mean()
    f["sent_mean20"] = m.rolling(20, min_periods=5).mean()
    f["sent_chg5"] = f["sent_mean5"] - f["sent_mean20"]
    f["neg_share5"] = neg.rolling(5, min_periods=2).mean()
    f["sent_std5"] = sd.rolling(5, min_periods=2).mean()
    return f


def forward_vol(df: pd.DataFrame) -> pd.Series:
    r = np.log(df["sp500"]).diff()
    return r.rolling(H).std().shift(-H) * np.sqrt(252)       # vol over days t+1 .. t+H


# ----------------------------------------------------------------- evaluation
def evaluate(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "n": int(len(y)), "positive_rate": float(np.mean(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "threshold": float(thr),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def make_model():
    return RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10,
                                  class_weight="balanced_subsample", n_jobs=-1,
                                  random_state=SEED)


# ----------------------------------------------------------------- main
def main():
    df = pd.read_csv("data/macro_market.csv", parse_dates=["date"], index_col="date")
    X_macro = macro_features(df)
    fvol = forward_vol(df)

    have_sent = os.path.exists("data/sentiment_daily.csv")
    X_sent = sentiment_features("data/sentiment_daily.csv", df.index) if have_sent else None

    idx = df.index
    is_train = idx <= TRAIN_END
    is_val = (idx > TRAIN_END) & (idx <= VAL_END)
    is_test = idx > VAL_END

    # label threshold from the TRAIN period only (top quartile of future volatility)
    vol_thr = float(fvol[is_train].quantile(0.75))
    y = (fvol > vol_thr).astype(float).where(fvol.notna())

    def purge(mask):  # drop the last H rows: their labels look into the next split
        pos = np.where(mask)[0]
        keep = np.zeros(len(mask), dtype=bool)
        keep[pos[:-H]] = True
        return keep

    sets = {"train": purge(is_train), "val": purge(is_val), "test": is_test & y.notna().values}

    experiments = {"VIX only (baseline)": X_macro[["vix"]],
                   "Past volatility only (baseline)": X_macro[["rv20"]],
                   "Macro only": X_macro}
    if have_sent:
        experiments["Sentiment only"] = X_sent
        experiments["Macro + Sentiment"] = pd.concat([X_macro, X_sent], axis=1)

    metrics, models, probs = {}, {}, {}
    for name, X in experiments.items():
        ok = X.notna().all(axis=1).values & y.notna().values
        tr, va, te = (sets["train"] & ok), (sets["val"] & ok), (sets["test"] & ok)
        m = make_model().fit(X[tr], y[tr].astype(int))
        p_va = m.predict_proba(X[va])[:, 1]
        thr = best_threshold(y[va].astype(int), p_va)       # threshold chosen on validation only
        p_te = m.predict_proba(X[te])[:, 1]
        metrics[name] = {"features": list(X.columns),
                         "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
                         "validation": evaluate(y[va].astype(int), p_va, thr),
                         "test": evaluate(y[te].astype(int), p_te, thr)}
        models[name] = m
        probs[name] = (y[te].astype(int).values, p_te)
        print(f"{name:34s} test AUC={metrics[name]['test']['roc_auc']:.3f}  "
              f"F1={metrics[name]['test']['f1']:.3f}  acc={metrics[name]['test']['accuracy']:.3f}")

    info = {"horizon_days": H, "high_risk_vol_threshold": vol_thr,
            "train_end": TRAIN_END, "val_end": VAL_END,
            "date_range": [str(idx.min().date()), str(idx.max().date())],
            "uses_sentiment": have_sent}
    json.dump({"setup": info, "experiments": metrics}, open(f"{OUT}/metrics.json", "w"), indent=2)

    rows = []
    for name, m in metrics.items():
        t = m["test"]
        rows.append({"Model": name, "Test AUC": t["roc_auc"], "Test PR-AUC": t["pr_auc"],
                     "Test F1": t["f1"], "Test Acc.": t["accuracy"], "Brier": t["brier"],
                     "Val AUC": m["validation"]["roc_auc"]})
    pd.DataFrame(rows).round(3).to_csv(f"{OUT}/metrics_table.csv", index=False)

    # ---- final model = best available (combined if sentiment exists)
    final_name = "Macro + Sentiment" if have_sent else "Macro only"
    Xf = experiments[final_name]
    ok_all = Xf.notna().all(axis=1)
    p_all = pd.Series(np.nan, index=idx)
    p_all[ok_all] = models[final_name].predict_proba(Xf[ok_all])[:, 1]
    out = pd.DataFrame({"sp500": df["sp500"], "risk_prob": p_all,
                        "risk_score": (100 * p_all).round(1), "future_vol": fvol,
                        "high_risk_label": y,
                        "split": np.where(is_train, "train", np.where(is_val, "validation", "test"))})
    out.to_csv(f"{OUT}/risk_scores.csv")
    joblib.dump({"model": models[final_name], "features": list(Xf.columns),
                 "threshold": metrics[final_name]["test"]["threshold"],
                 "vol_threshold": vol_thr, "name": final_name}, f"{OUT}/model.joblib")

    # ---- figures
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, (yt, pt) in probs.items():
        fpr, tpr, _ = roc_curve(yt, pt)
        ax.plot(fpr, tpr, label=f"{name} (AUC {metrics[name]['test']['roc_auc']:.2f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test period (2021-2023)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_roc.png", dpi=200); plt.close(fig)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1.4]})
    a1.plot(df.index, df["sp500"], color="black", lw=0.8); a1.set_ylabel("S&P 500")
    a1.set_title("S&P 500 and dynamic risk score")
    a2.plot(out.index, out["risk_score"], color="firebrick", lw=0.8)
    a2.axhline(100 * metrics[final_name]["test"]["threshold"], color="gray", ls="--", lw=0.8)
    a2.set_ylabel("Risk score (0-100)")
    for edge in (TRAIN_END, VAL_END):
        a1.axvline(pd.Timestamp(edge), color="steelblue", ls=":"); a2.axvline(pd.Timestamp(edge), color="steelblue", ls=":")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_risk_score.png", dpi=200); plt.close(fig)

    imp = pd.Series(models[final_name].feature_importances_, index=Xf.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1))
    ax.barh(imp.index, imp.values, color="steelblue"); ax.set_xlabel("Importance")
    ax.set_title(f"Feature importance ({final_name})")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_importance.png", dpi=200); plt.close(fig)
    imp.sort_values(ascending=False).to_csv(f"{OUT}/feature_importance.csv")

    cm = np.array(metrics[final_name]["test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Low risk", "High risk"]); ax.set_yticks([0, 1], ["Low risk", "High risk"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Test confusion matrix")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_confusion.png", dpi=200); plt.close(fig)

    print("\nSaved everything to results/")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
