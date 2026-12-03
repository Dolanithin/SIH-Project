"""
pipeline.py - Cleaning, sentiment models, topic modelling, time-series (SIH1357)
Run standalone for a metrics report:  python pipeline.py
"""
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------------------------------------------------------- 1. CLEANING
# keep negations: they carry sentiment ("not good")
STOPWORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "nor", "against", "never"}
STOPWORDS |= {"rt", "amp", "via"}

def clean_text(text: str) -> str:
    """Lowercase, strip URLs/handles/hashtag symbols/emojis/punctuation/numbers, remove stopwords."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)      # URLs
    text = re.sub(r"@\w+", " ", text)                        # @handles
    text = re.sub(r"#", " ", text)                           # keep hashtag word, drop '#'
    text = re.sub(r"[^a-z\s]", " ", text)                    # emojis, digits, punctuation
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)

# ------------------------------------------------------------- 2. SENTIMENT
vader = SentimentIntensityAnalyzer()
# domain lexicon: trade words VADER does not know
vader.lexicon.update({"relief": 2.0, "hike": -1.8, "dumping": -1.5, "deficit": -1.5, "surplus": 1.8,
                      "congestion": -1.8, "incentive": 1.6, "subsidy": 1.2, "ban": -1.8, "ignored": -2.0,
                      "record": 1.5, "boost": 2.0, "competitive": 1.5, "chaos": -2.5, "rationalisation": 1.0})

def vader_score(raw_text: str) -> float:
    return vader.polarity_scores(raw_text)["compound"]   # VADER works best on raw text (caps, '!' matter)

def vader_label(score: float) -> str:
    return "positive" if score >= 0.05 else "negative" if score <= -0.05 else "neutral"

def train_sentiment_models(df: pd.DataFrame):
    """Baseline (TF-IDF+LR / RF), VADER-only, and Hybrid (TF-IDF + VADER score -> LR). Returns models + metrics."""
    X_tr, X_te, y_tr, y_te = train_test_split(df, df["label"], test_size=0.25, random_state=42, stratify=df["label"])
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr_t = tfidf.fit_transform(X_tr["clean"]); Xte_t = tfidf.transform(X_te["clean"])

    models, results = {}, {}
    lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr_t, y_tr)
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(Xtr_t, y_tr)

    v_te = X_te["text"].map(vader_score)
    v_pred = v_te.map(vader_label)

    # Hybrid: stack VADER compound score as an extra feature
    def stack(Xt, raw):
        return hstack([Xt, csr_matrix(raw.map(vader_score).values.reshape(-1, 1) * 2)]).tocsr()
    hyb = LogisticRegression(max_iter=1000, class_weight="balanced").fit(stack(Xtr_t, X_tr["text"]), y_tr)

    preds = {"TF-IDF + Logistic Regression": lr.predict(Xte_t),
             "TF-IDF + Random Forest": rf.predict(Xte_t),
             "VADER (lexicon)": v_pred.values,
             "Hybrid (TF-IDF + VADER + LR)": hyb.predict(stack(Xte_t, X_te["text"]))}
    for name, p in preds.items():
        results[name] = {"accuracy": accuracy_score(y_te, p), "f1_macro": f1_score(y_te, p, average="macro")}
    reports = {n: classification_report(y_te, p, zero_division=0) for n, p in preds.items()}
    models = {"tfidf": tfidf, "hybrid": hyb, "stack": stack}
    return models, pd.DataFrame(results).T.round(3), reports

def predict_sentiment(df, models):
    Xt = models["tfidf"].transform(df["clean"])
    df["sentiment"] = models["hybrid"].predict(models["stack"](Xt, df["text"]))
    df["sentiment_score"] = df["text"].map(vader_score)       # continuous score in [-1, 1]
    return df

# Optional advanced model: DistilBERT (needs `pip install transformers torch`; ~250MB download)
def transformer_sentiment(texts, batch=32):
    from transformers import pipeline as hf_pipeline
    clf = hf_pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", truncation=True)
    return [r["label"].lower() for r in clf(list(texts), batch_size=batch)]

# ------------------------------------------------------------- 3. TOPICS
TOPIC_SEEDS = {   # used only to NAME the unsupervised clusters
    "Tariffs & Customs Duty": {"tariff", "customs", "duty", "duties", "dumping", "slabs"},
    "Exports & Imports": {"export", "exports", "exporters", "imports", "import", "port", "shipments", "deficit", "surplus"},
    "MSME Schemes": {"msme", "msmes", "scheme", "loan", "loans", "udyam", "subsidy", "small"},
    "FTA & Trade Agreements": {"fta", "agreement", "negotiations", "talks", "deal", "trade agreement"},
    "Policy Announcements": {"policy", "announcement", "announces", "reforms", "incentive", "notifies", "framework"},
}

def topic_text(clean: str) -> str:
    """Drop opinion words (VADER lexicon) so clusters form around SUBJECT matter, not sentiment."""
    keep = set().union(*TOPIC_SEEDS.values())
    return " ".join(w for w in clean.split() if w in keep or w not in vader.lexicon)

def fit_topics(df):
    """Seeded (guided) KMeans: centroids start at domain keyword profiles, then KMeans refines them on the data."""
    vec = TfidfVectorizer(max_df=0.6, min_df=2, ngram_range=(1, 2))
    X = vec.fit_transform(df["clean"].map(topic_text))
    names = list(TOPIC_SEEDS)
    init = vec.transform([" ".join(TOPIC_SEEDS[n]) for n in names]).toarray()
    km = KMeans(n_clusters=len(names), init=init, n_init=1, random_state=42).fit(X)
    terms = np.array(vec.get_feature_names_out())
    top = {n: terms[np.argsort(km.cluster_centers_[i])[::-1][:8]].tolist() for i, n in enumerate(names)}
    df["topic"] = [names[c] for c in km.labels_]
    return df, top

# ------------------------------------------------------------- 4. TIME SERIES
def sentiment_timeseries(df, freq="W"):
    d = df.copy(); d["date"] = pd.to_datetime(d["date"])
    ts = (d.groupby([pd.Grouper(key="date", freq=freq), "sentiment"]).size().unstack(fill_value=0))
    for c in ["positive", "negative", "neutral"]: ts[c] = ts.get(c, 0)
    ts = ts[["positive", "negative", "neutral"]]
    ts["net_sentiment"] = (ts["positive"] - ts["negative"]) / ts.sum(axis=1)        # NSS in [-1, 1]
    ts["avg_score"] = d.groupby(pd.Grouper(key="date", freq=freq))["sentiment_score"].mean()
    ts["net_smooth"] = ts["net_sentiment"].rolling(3, min_periods=1).mean()
    return ts.reset_index()

# ------------------------------------------------------------- ORCHESTRATOR
def run_pipeline(df):
    df = df.copy()
    df["clean"] = df["text"].map(clean_text)
    models, metrics, reports = train_sentiment_models(df)
    df = predict_sentiment(df, models)
    df, topic_terms = fit_topics(df)
    ts = sentiment_timeseries(df)
    return df, ts, metrics, reports, topic_terms

if __name__ == "__main__":
    df = pd.read_csv("trade_posts.csv")
    df, ts, metrics, reports, topic_terms = run_pipeline(df)
    print("\n=== MODEL COMPARISON ===\n", metrics)
    print("\n=== HYBRID REPORT ===\n", reports["Hybrid (TF-IDF + VADER + LR)"])
    print("=== TOPICS ===")
    for t, w in topic_terms.items(): print(f"{t:26s}", w)
    if "topic_gt" in df:
        from sklearn.metrics import adjusted_rand_score
        pur = pd.crosstab(df["topic"], df["topic_gt"]).max(axis=1).sum() / len(df)
        print(f"\nTopic purity vs ground truth: {pur:.2f} | ARI: {adjusted_rand_score(df['topic_gt'], df['topic']):.2f}")
    print("\n=== TOPIC x SENTIMENT ===\n", pd.crosstab(df["topic"], df["sentiment"]))
    print("\n=== WEEKLY TREND (head) ===\n", ts.head())
