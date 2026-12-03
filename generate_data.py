"""
generate_data.py - Synthetic trade-policy social media dataset (SIH1357)
Columns: date, text, source, engagement  (+ label = annotated sentiment for supervised training, topic_gt = ground-truth topic used ONLY to evaluate clustering)
Run:  python generate_data.py
"""
import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

# topic -> sentiment -> sentence templates
TEMPLATES = {
    "Tariffs & Customs Duty": {
        "positive": [
            "Great move! Reduction in customs duty on machinery will boost manufacturing",
            "Lower import tariff on raw materials is a welcome relief for industry",
            "Customs duty rationalisation makes our products more competitive, excellent step",
            "Happy to see simplified tariff slabs, this will help traders a lot",
        ],
        "negative": [
            "Hike in customs duty will hurt small manufacturers badly, terrible decision",
            "New tariff on imports raises input costs, very disappointing for industry",
            "Anti-dumping duty delays are frustrating exporters, policy is a mess",
            "Higher import duties will increase prices for consumers, worst move",
        ],
        "neutral": [
            "Ministry notifies revised customs duty rates effective next month",
            "Tariff schedule for electronics under review by the finance committee",
            "Customs department releases circular on duty classification of goods",
            "Import tariff data for the quarter published on the official portal",
        ],
    },
    "Exports & Imports": {
        "positive": [
            "India's exports hit a record high this quarter, fantastic growth",
            "Export incentives are working, shipments to Europe up strongly",
            "Trade surplus improving, great news for the economy and exporters",
            "Smooth port clearance cut export delays, really impressive progress",
        ],
        "negative": [
            "Export orders falling due to container shortage, exporters are worried",
            "Rising trade deficit is alarming, imports far exceed exports",
            "Port congestion is crushing exporters, no relief from authorities",
            "Import dependence on China keeps growing, poor planning by policymakers",
        ],
        "neutral": [
            "Commerce ministry releases monthly export import data",
            "Exports of textiles and imports of crude oil reported for the month",
            "DGFT issues notification on export import code procedures",
            "Trade statistics for the quarter to be announced on Friday",
        ],
    },
    "MSME Schemes": {
        "positive": [
            "MSME credit guarantee scheme is a lifesaver for small businesses, thank you",
            "Easy loans under the new MSME scheme will empower entrepreneurs, brilliant",
            "Udyam registration is simple and helpful, great support for small units",
            "Subsidy for MSME exporters is excellent, will create many jobs",
        ],
        "negative": [
            "MSME scheme paperwork is a nightmare, small businesses still not getting loans",
            "Delayed MSME subsidy payments are killing small units, pathetic",
            "MSMEs ignored again in the policy, very unfair to small industries",
            "Banks reject MSME loan applications despite the scheme, so frustrating",
        ],
        "neutral": [
            "Ministry launches portal for MSME scheme applications",
            "MSME ministry to hold stakeholder consultation next week",
            "Guidelines for the MSME credit scheme uploaded on the website",
            "Udyam registration numbers crossed a new count as per government data",
        ],
    },
    "FTA & Trade Agreements": {
        "positive": [
            "India UK FTA is a historic win, will open huge markets for our exporters",
            "Excellent progress in FTA talks, great opportunity for farmers and industry",
            "New trade agreement will cut tariffs and boost jobs, very promising",
            "Proud of negotiators, the FTA gives Indian goods a strong advantage",
        ],
        "negative": [
            "FTA with cheap-import nations will destroy local industry, big mistake",
            "Trade agreement lacks safeguards for farmers, deeply worrying",
            "Negotiations on FTA lack transparency, stakeholders are being ignored",
            "This FTA will widen our trade deficit, terrible deal for India",
        ],
        "neutral": [
            "Next round of FTA negotiations scheduled in New Delhi",
            "Commerce minister meets delegation to discuss trade agreement terms",
            "FTA text under legal scrubbing before signing",
            "Joint statement issued after the trade agreement working group meeting",
        ],
    },
    "Policy Announcements": {
        "positive": [
            "New Foreign Trade Policy is forward looking and business friendly, well done",
            "Production linked incentive announcement is a game changer for industry",
            "Ease of doing business reforms are working, applause for the ministry",
            "Single window clearance announcement is a fantastic step for traders",
        ],
        "negative": [
            "New policy announcement is confusing and badly implemented, industry upset",
            "Sudden export ban announcement caused chaos, no consultation at all",
            "Policy changes every month, no stability for businesses, disappointing",
            "Another announcement with no clarity, trade bodies are furious",
        ],
        "neutral": [
            "Ministry of Commerce and Industry announces new policy framework",
            "Press conference on industrial policy to be held tomorrow",
            "Government notifies amendments to the foreign trade policy",
            "Cabinet to review industrial corridor proposals this week",
        ],
    },
}

SOURCES = ["Twitter/X", "Facebook", "LinkedIn", "News Comments", "Reddit"]
SRC_P = [0.45, 0.15, 0.15, 0.15, 0.10]
HANDLES = ["@PiyushGoyal", "@commerce_india", "@FIEO_India", "@msme_india", "@tradeguy22", "@exporter_ravi"]
HASHTAGS = ["#Trade", "#Exports", "#MSME", "#FTA", "#Tariff", "#MakeInIndia", "#Customs", "#Economy"]
EMOJIS = {"positive": ["👍", "🔥", "🙌", "😊"], "negative": ["😡", "👎", "😞", "🤦"], "neutral": ["📢", "📰", "ℹ️", ""]}
URLS = ["https://t.co/xYz12Ab", "http://bit.ly/3trade", "https://news.in/trade-policy-2025"]

def noisy(text, sentiment):
    """Add social-media noise: handles, hashtags, URLs, emojis, repeated punctuation, CAPS."""
    if random.random() < 0.5: text = random.choice(HANDLES) + " " + text
    if random.random() < 0.6: text += " " + random.choice(HASHTAGS)
    if random.random() < 0.3: text += " " + random.choice(URLS)
    if random.random() < 0.5: text += " " + random.choice(EMOJIS[sentiment])
    if random.random() < 0.2: text += "!!!" if sentiment != "neutral" else "..."
    if random.random() < 0.1: text = text.upper()
    if random.random() < 0.1: text = "RT " + text
    return text

def generate(n=1800, days=180, label_noise=0.06, start="2025-01-01"):
    dates = pd.date_range(start, periods=days)
    rows = []
    for _ in range(n):
        topic = random.choice(list(TEMPLATES))
        d = random.choice(dates)
        # Sentiment drifts over time: simulates a policy event (big dip around day ~90 = tariff hike)
        t = (d - dates[0]).days / days
        p_neg = 0.30 + 0.25 * np.exp(-((t - 0.5) ** 2) / 0.01)
        p_pos = 0.35 + 0.15 * t - 0.10 * np.exp(-((t - 0.5) ** 2) / 0.01)
        p_neu = max(0.05, 1 - p_neg - p_pos)
        probs = np.array([p_pos, p_neg, p_neu]); probs /= probs.sum()
        sent = np.random.choice(["positive", "negative", "neutral"], p=probs)
        text = noisy(random.choice(TEMPLATES[topic][sent]), sent)
        label = sent
        if random.random() < label_noise:  # annotator noise -> realistic (non-100%) accuracy
            label = random.choice([s for s in ["positive", "negative", "neutral"] if s != sent])
        eng = int(np.random.lognormal(3, 1.2) * (1.8 if sent == "negative" else 1.0))
        rows.append({"date": d.date(), "text": text, "source": np.random.choice(SOURCES, p=SRC_P),
                     "engagement": eng, "label": label, "topic_gt": topic})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

if __name__ == "__main__":
    df = generate()
    df.to_csv("trade_posts.csv", index=False)
    print(f"Saved trade_posts.csv with {len(df)} posts")
    print(df.head())
