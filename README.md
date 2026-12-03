# SIH1357 – Social Media Sentiment Analysis & Topic Tracking (Ministry of Commerce & Industry)
CO1 | Bloom's L5 (Evaluate)

## Run in under 5 minutes
**Local**
```
pip install -r requirements.txt
python generate_data.py      # creates trade_posts.csv (1800 posts)
python pipeline.py           # prints metrics, topics, trend (for your report screenshots)
streamlit run app.py         # dashboard at http://localhost:8501
```
**Google Colab**
```
!pip install -q streamlit plotly vaderSentiment pyngrok
# upload the 4 files (generate_data.py, pipeline.py, app.py, requirements.txt), then:
!python generate_data.py && python pipeline.py
```
(To view the dashboard in Colab use `!streamlit run app.py &>/dev/null & ` + pyngrok tunnel, or just present the `pipeline.py` output.)

**Streamlit Cloud**: push the folder to GitHub -> share.streamlit.io -> New app -> main file `app.py`.

## Architecture
generate_data.py -> clean_text -> {TF-IDF+LR, TF-IDF+RF, VADER, Hybrid} -> seeded KMeans topics -> weekly time series -> Streamlit

## Explanation per module (for your presentation)
1. **Data (generate_data.py)** – 1800 synthetic posts, 5 topics x 3 sentiments, with realistic noise (URLs, @handles,
   hashtags, emojis, CAPS, RT). Sentiment drifts over time with a deliberate dip mid-period (simulated tariff-hike reaction).
   6% label noise mimics annotator disagreement, so accuracy is realistic, not 100%.
2. **Cleaning** – lowercase, remove URLs/handles/emojis/digits/punctuation, stopwords removed (negations like "not" are kept).
3. **Sentiment** – Baseline: TF-IDF (1-2 grams) + Logistic Regression / Random Forest. Lexicon: VADER with a custom trade
   vocabulary (hike, deficit, surplus, dumping...). Hybrid: VADER score added as an extra feature to TF-IDF + LR.
   Optional deep model: `transformer_sentiment()` uses DistilBERT (needs transformers+torch; off by default to stay fast).
4. **Topics** – opinion words are removed, then *seeded KMeans* on TF-IDF (centroids initialised from domain keywords).
   Evaluated with purity and Adjusted Rand Index against ground truth (`topic_gt`).
5. **Time series** – weekly counts + Net Sentiment Score = (pos - neg)/total, with a 3-period moving average to find
   sentiment dips after policy events.
6. **Dashboard** – KPIs, pie/bar distributions, topic distribution, sentiment-by-topic, trend charts, filterable posts table,
   CSV download, model comparison tab, and upload of your own CSV.

## Results (seed 42, 25% hold-out)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.936 | 0.934 |
| TF-IDF + Random Forest | 0.902 | 0.899 |
| VADER (lexicon only) | 0.833 | 0.819 |
| Hybrid (TF-IDF + VADER + LR) | 0.936 | 0.934 |
Topic clustering purity ≈ 0.88, ARI ≈ 0.74.

## Limitations & future work (L5 evaluation – say this in viva)
- Data is synthetic, so scores are optimistic; real tweets are sarcastic, code-mixed (Hinglish) and noisier.
- Use real data via Twitter/X API, Reddit (PRAW) or news comments; upload CSV in the dashboard.
- Upgrade: fine-tune DistilBERT / IndicBERT for Hinglish, use BERTopic for topics, add alerting on sentiment drops.
