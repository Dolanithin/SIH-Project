"""
app.py - Streamlit dashboard: Social Media Sentiment & Topic Tracking (SIH1357)
Run:  streamlit run app.py
"""
import os
import pandas as pd
import plotly.express as px
import streamlit as st
from generate_data import generate
from pipeline import run_pipeline

st.set_page_config(page_title="Trade Policy Sentiment Tracker", page_icon="📊", layout="wide")
COLORS = {"positive": "#2ca02c", "negative": "#d62728", "neutral": "#7f7f7f"}

@st.cache_data(show_spinner="Running NLP pipeline...")
def load(uploaded=None):
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif os.path.exists("trade_posts.csv"):
        df = pd.read_csv("trade_posts.csv")
    else:
        df = generate(); df.to_csv("trade_posts.csv", index=False)
    if "label" not in df:   # uploaded real data without labels -> bootstrap labels from VADER
        from pipeline import vader_score, vader_label
        df["label"] = df["text"].map(vader_score).map(vader_label)
    return run_pipeline(df)

st.title("📊 Social Media Sentiment Analysis & Topic Tracking")
st.caption("Ministry of Commerce and Industry | SIH1357 | Trade-policy discourse monitor")

# ---- sidebar
up = st.sidebar.file_uploader("Upload your own CSV (date, text, source, engagement)", type="csv")
df, ts, metrics, reports, topic_terms = load(up)
df["date"] = pd.to_datetime(df["date"])

st.sidebar.header("Filters")
dmin, dmax = df["date"].min().date(), df["date"].max().date()
rng = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
topics = st.sidebar.multiselect("Topic", sorted(df["topic"].unique()), default=sorted(df["topic"].unique()))
sources = st.sidebar.multiselect("Source", sorted(df["source"].unique()), default=sorted(df["source"].unique()))
sents = st.sidebar.multiselect("Sentiment", ["positive", "negative", "neutral"], default=["positive", "negative", "neutral"])
kw = st.sidebar.text_input("Keyword search")

start, end = (rng[0], rng[1]) if len(rng) == 2 else (dmin, dmax)
f = df[(df["date"].dt.date >= start) & (df["date"].dt.date <= end) & df["topic"].isin(topics)
       & df["source"].isin(sources) & df["sentiment"].isin(sents)]
if kw: f = f[f["text"].str.contains(kw, case=False, na=False)]
if f.empty: st.warning("No posts match the filters."); st.stop()

# ---- KPIs
vc = f["sentiment"].value_counts(normalize=True)
nss = vc.get("positive", 0) - vc.get("negative", 0)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Posts", f"{len(f):,}")
c2.metric("Positive", f"{vc.get('positive', 0):.0%}")
c3.metric("Negative", f"{vc.get('negative', 0):.0%}")
c4.metric("Net Sentiment Score", f"{nss:+.2f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Topics", "Trend", "Posts", "Model Performance"])

with tab1:
    a, b = st.columns(2)
    cnt = f["sentiment"].value_counts().reset_index(); cnt.columns = ["sentiment", "count"]
    a.plotly_chart(px.pie(cnt, names="sentiment", values="count", hole=0.4, color="sentiment",
                          color_discrete_map=COLORS, title="Overall Sentiment Distribution"), use_container_width=True)
    sb = pd.crosstab(f["source"], f["sentiment"]).reset_index().melt("source", var_name="sentiment", value_name="posts")
    b.plotly_chart(px.bar(sb, x="source", y="posts", color="sentiment", color_discrete_map=COLORS,
                          title="Sentiment by Source", barmode="group"), use_container_width=True)

with tab2:
    a, b = st.columns(2)
    tc = f["topic"].value_counts().reset_index(); tc.columns = ["topic", "posts"]
    a.plotly_chart(px.bar(tc, x="posts", y="topic", orientation="h", title="Topic Distribution",
                          color="topic"), use_container_width=True)
    ts_ = pd.crosstab(f["topic"], f["sentiment"], normalize="index").reset_index().melt("topic", var_name="sentiment", value_name="share")
    b.plotly_chart(px.bar(ts_, x="topic", y="share", color="sentiment", color_discrete_map=COLORS,
                          title="Sentiment Share by Topic", barmode="stack"), use_container_width=True)
    st.subheader("Top terms per discovered topic")
    st.table(pd.DataFrame({"Topic": list(topic_terms), "Top keywords": [", ".join(v) for v in topic_terms.values()]}))

with tab3:
    freq = st.radio("Aggregation", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True)
    from pipeline import sentiment_timeseries
    t = sentiment_timeseries(f, {"Daily": "D", "Weekly": "W", "Monthly": "ME"}[freq])
    long = t.melt("date", ["positive", "negative", "neutral"], var_name="sentiment", value_name="posts")
    st.plotly_chart(px.line(long, x="date", y="posts", color="sentiment", color_discrete_map=COLORS,
                            markers=True, title=f"{freq} Sentiment Volume"), use_container_width=True)
    n = px.line(t, x="date", y=["net_sentiment", "net_smooth"], title="Net Sentiment Score (pos - neg share) + 3-period moving average")
    n.add_hline(y=0, line_dash="dash"); st.plotly_chart(n, use_container_width=True)
    low = t.loc[t["net_sentiment"].idxmin()]
    st.info(f"⚠️ Lowest sentiment period: **{low['date'].date()}** (net score {low['net_sentiment']:+.2f}). Likely policy-event reaction.")

with tab4:
    show = f.sort_values("engagement", ascending=False)[["date", "source", "topic", "sentiment", "sentiment_score", "engagement", "text"]]
    show["date"] = show["date"].dt.date
    st.dataframe(show.head(200), use_container_width=True, height=450)
    st.download_button("Download filtered CSV", show.to_csv(index=False), "filtered_posts.csv")

with tab5:
    st.subheader("Model comparison (25% hold-out test set)")
    st.dataframe(metrics)
    st.bar_chart(metrics)
    pick = st.selectbox("Classification report", list(reports))
    st.code(reports[pick])
