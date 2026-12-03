"""
Step 4: Streamlit dashboard for the dynamic risk score.

Run:  streamlit run app.py
Needs the outputs of train.py (results/) and, optionally, data/sentiment_daily.csv.
"""
import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Dynamic Risk Scoring System", layout="wide")
RES = "results"

needed = [f"{RES}/risk_scores.csv", f"{RES}/metrics.json", f"{RES}/feature_importance.csv"]
if not all(os.path.exists(p) for p in needed):
    st.error("Results not found. Run `python train.py` first.")
    st.stop()


@st.cache_data
def load():
    scores = pd.read_csv(f"{RES}/risk_scores.csv", parse_dates=["date"], index_col="date")
    with open(f"{RES}/metrics.json") as f:
        metrics = json.load(f)
    imp = pd.read_csv(f"{RES}/feature_importance.csv", index_col=0).iloc[:, 0]
    sent = None
    if os.path.exists("data/sentiment_daily.csv"):
        sent = pd.read_csv("data/sentiment_daily.csv", parse_dates=["date"], index_col="date")
    return scores, metrics, imp, sent


scores, metrics, imp, sent = load()
setup = metrics["setup"]
valid = scores.dropna(subset=["risk_score"])

st.title("Dynamic Risk Scoring System")
st.caption("Macroeconomic data + NLP sentiment (FinBERT) -> probability that the next "
           f"{setup['horizon_days']} trading days are high-volatility. "
           "Exploratory decision support, not investment advice.")

st.sidebar.header("Controls")
d_min, d_max = valid.index.min().date(), valid.index.max().date()
start, end = st.sidebar.date_input("Date range", (d_min, d_max), min_value=d_min, max_value=d_max)
sel = st.sidebar.slider("Inspect a date", min_value=d_min, max_value=d_max, value=d_max)
view = valid.loc[str(start):str(end)]

row = valid.loc[valid.index <= pd.Timestamp(sel)].iloc[-1]
score = float(row["risk_score"])
band = "Low" if score < 33 else ("Moderate" if score < 67 else "High")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Risk score (0-100)", f"{score:.0f}", band)
c2.metric("S&P 500", f"{row['sp500']:,.0f}")
c3.metric("Data split", str(row["split"]))
fv = row["future_vol"]
c4.metric("Realised vol, next 20d", "n/a" if pd.isna(fv) else f"{100 * fv:.1f}%")
st.caption("Bands (Low < 33 <= Moderate < 67 <= High) are descriptive screening bands, "
           "not calibrated probabilities or regulatory thresholds.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Risk score", "Model comparison", "Drivers",
                                        "Sentiment", "Limitations"])

with tab1:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=view.index, y=view["sp500"], name="S&P 500", line=dict(color="black", width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=view.index, y=view["risk_score"], name="Risk score", line=dict(color="firebrick", width=1)), 2, 1)
    for edge in (setup["train_end"], setup["val_end"]):
        fig.add_vline(x=pd.Timestamp(edge).timestamp() * 1000, line_dash="dot", line_color="steelblue")
    fig.add_vline(x=pd.Timestamp(sel).timestamp() * 1000, line_color="green")
    fig.update_yaxes(title_text="S&P 500", row=1, col=1)
    fig.update_yaxes(title_text="Risk score", range=[0, 100], row=2, col=1)
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Dotted lines mark the end of the training and validation periods. "
               "Only the part to the right of the second line is out-of-sample.")

with tab2:
    exps = metrics["experiments"]
    table = pd.DataFrame([{"Model": k, "Test ROC-AUC": v["test"]["roc_auc"], "Test PR-AUC": v["test"]["pr_auc"],
                           "Test F1": v["test"]["f1"], "Test accuracy": v["test"]["accuracy"],
                           "Brier": v["test"]["brier"], "Validation ROC-AUC": v["validation"]["roc_auc"]}
                          for k, v in exps.items()]).set_index("Model").round(3)
    st.dataframe(table, use_container_width=True)
    if os.path.exists(f"{RES}/fig_roc.png"):
        st.image(f"{RES}/fig_roc.png", caption="ROC curves on the test period")

with tab3:
    top = imp.sort_values().tail(15)
    fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color="steelblue"))
    fig.update_layout(height=450, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Random forest importance")
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    if sent is None:
        st.info("No sentiment data yet. Run `python sentiment.py <news.csv>` and then `python train.py`.")
    else:
        s = sent.loc[str(start):str(end)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s.index, y=s["sent_mean"].rolling(20, min_periods=5).mean(),
                                 name="FinBERT sentiment (20-day mean)", line=dict(color="darkgreen")))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="positive - negative")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Headlines are sampled per day and scored with ProsusAI/finbert. "
                   "Sentiment features are lagged one day to avoid look-ahead.")

with tab5:
    st.markdown(
        "- The score is a model output trained on one market (S&P 500) and one period (2010-2023); it is not validated elsewhere.\n"
        "- Volatility labels depend on a threshold taken from the training period.\n"
        "- Past volatility and the VIX are strong predictors; the model's added value must be judged against those baselines.\n"
        "- News headlines are a daily sample and ignore weekends; sentiment is machine-generated.\n"
        "- Nothing here is investment advice or a risk certification.")
