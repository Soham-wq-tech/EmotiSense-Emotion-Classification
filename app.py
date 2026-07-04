import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import string
import re
import pickle
import os
import time
from collections import Counter

import nltk
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EmotiSense – Emotion Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(102,126,234,0.3);
    }
    .main-header h1 { font-size: 2.6rem; font-weight: 700; margin: 0; }
    .main-header p  { font-size: 1.1rem; opacity: 0.85; margin: 0.4rem 0 0; }

    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        border-left: 4px solid #667eea;
    }
    .metric-card h3 { font-size: 2rem; font-weight: 700; color: #667eea; margin: 0; }
    .metric-card p  { color: #6b7280; font-size: 0.85rem; margin: 0.2rem 0 0; }

    .emotion-badge {
        display: inline-block;
        padding: 0.5rem 1.2rem;
        border-radius: 50px;
        font-size: 1.4rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    .result-box {
        background: linear-gradient(135deg, #f5f7ff 0%, #eff1ff 100%);
        border: 2px solid #667eea;
        border-radius: 16px;
        padding: 1.8rem;
        margin: 1rem 0;
    }
    .step-box {
        background: #f9fafb;
        border-left: 3px solid #667eea;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
    }
    .sidebar-info {
        background: linear-gradient(135deg, #667eea22, #764ba222);
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    div[data-testid="stSidebar"] { background: #0f0f1a; color: white; }
    div[data-testid="stSidebar"] .css-1d391kg { color: white; }
</style>
""", unsafe_allow_html=True)

# ── Emotion Metadata ──────────────────────────────────────────────────────────
EMOTION_META = {
    "sadness":  {"emoji": "😢", "color": "#3b82f6"},
    "joy":      {"emoji": "😄", "color": "#f59e0b"},
    "love":     {"emoji": "❤️",  "color": "#ef4444"},
    "anger":    {"emoji": "😠", "color": "#dc2626"},
    "fear":     {"emoji": "😨", "color": "#8b5cf6"},
    "surprise": {"emoji": "😲", "color": "#10b981"},
}

# ── NLP Helpers ───────────────────────────────────────────────────────────────
nltk.download("stopwords", quiet=True)
nltk.download("punkt",     quiet=True)
STOP_WORDS = set(stopwords.words("english"))

def preprocess(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = "".join(c for c in text if c.isascii())
    tokens = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(tokens)

def preprocess_steps(text: str):
    steps = []
    steps.append(("Original",             text))
    text = text.lower();                  steps.append(("Lowercase",        text))
    text = text.translate(str.maketrans("", "", string.punctuation))
    steps.append(("Remove punctuation", text))
    text = re.sub(r"\d+", "", text);      steps.append(("Remove numbers",   text))
    text = "".join(c for c in text if c.isascii())
    steps.append(("Remove emojis",      text))
    tokens = [w for w in text.split() if w not in STOP_WORDS]
    steps.append(("Remove stopwords",   " ".join(tokens)))
    return steps, " ".join(tokens)

# ── Model Training / Caching ──────────────────────────────────────────────────
MODEL_CACHE = os.path.join(os.path.dirname(__file__), "emotisense_models.pkl")

@st.cache_resource(show_spinner=False)
def load_or_train():
    if os.path.exists(MODEL_CACHE):
        with open(MODEL_CACHE, "rb") as f:
            return pickle.load(f)

    # ── build synthetic dataset (no file upload needed) ──
    samples = {
        "sadness":  [
            "i feel so lonely and sad today",
            "i am heartbroken and devastated",
            "everything feels hopeless and dark",
            "i miss you so much it hurts",
            "i cried myself to sleep last night",
            "life feels meaningless right now",
            "i am feeling very down and depressed",
            "nobody cares about me at all",
            "i lost my best friend and i am grieving",
            "i feel empty inside",
        ],
        "joy":      [
            "i am so happy and excited today",
            "this is the best day of my life",
            "i feel amazing and full of energy",
            "everything is going great and i love it",
            "i am thrilled about the good news",
            "my heart is full of happiness",
            "i feel so joyful and cheerful",
            "today was a fantastic day",
            "i am overjoyed with the results",
            "life is beautiful and wonderful",
        ],
        "love":     [
            "i love you more than anything",
            "you make my heart sing with joy",
            "i am deeply in love with you",
            "you are the most important person in my life",
            "my heart beats only for you",
            "i feel so loved and cherished",
            "you complete me in every way",
            "i adore you with all my heart",
            "being with you makes everything perfect",
            "you are my everything and i love you",
        ],
        "anger":    [
            "i am so angry i could explode",
            "this makes me furious and enraged",
            "i hate when people lie to me",
            "i am absolutely outraged by this behavior",
            "how dare they treat me this way",
            "this is infuriating and unacceptable",
            "i am fed up with this nonsense",
            "my blood is boiling with rage",
            "i am furious at the unfair treatment",
            "this injustice makes me very angry",
        ],
        "fear":     [
            "i am terrified and scared to death",
            "this situation makes me very anxious",
            "i am afraid of what might happen next",
            "i have a deep sense of dread",
            "i am nervous and frightened about tomorrow",
            "the thought of it fills me with horror",
            "i am overwhelmed with worry and panic",
            "i cannot stop feeling scared and anxious",
            "i am petrified of what is coming",
            "i feel an intense fear right now",
        ],
        "surprise": [
            "i cannot believe this happened",
            "this is absolutely shocking and unexpected",
            "wow i am completely taken aback",
            "i never expected this to happen",
            "i am stunned by this revelation",
            "this is so surprising and astonishing",
            "i am amazed by the unexpected turn",
            "i did not see this coming at all",
            "what a stunning and surprising development",
            "i am completely blown away by this",
        ],
    }

    rows = []
    for label, texts in samples.items():
        for t in texts:
            rows.append({"text": t, "emotion": label})

    # augment
    import random
    random.seed(42)
    for label, texts in samples.items():
        for _ in range(40):
            t1 = random.choice(texts)
            t2 = random.choice(texts)
            words1 = t1.split();  words2 = t2.split()
            cut = random.randint(2, max(2, len(words1) - 1))
            combined = " ".join(words1[:cut] + words2[max(0, len(words2)//2):])
            rows.append({"text": combined, "emotion": label})

    df = pd.DataFrame(rows)
    df["clean"] = df["text"].apply(preprocess)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["emotion"], test_size=0.20, random_state=42, stratify=df["emotion"]
    )

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_tr  = tfidf.fit_transform(X_train)
    X_te  = tfidf.transform(X_test)

    bow   = CountVectorizer(max_features=5000)
    X_tr_bow = bow.fit_transform(X_train)
    X_te_bow = bow.transform(X_test)

    nb_bow  = MultinomialNB(); nb_bow.fit(X_tr_bow, y_train)
    nb_tfidf = MultinomialNB(); nb_tfidf.fit(X_tr, y_train)
    lr       = LogisticRegression(max_iter=1000, C=1.0); lr.fit(X_tr, y_train)

    results = {
        "Naive Bayes (BoW)":   accuracy_score(y_test, nb_bow.predict(X_te_bow)),
        "Naive Bayes (TF-IDF)":accuracy_score(y_test, nb_tfidf.predict(X_te)),
        "Logistic Regression": accuracy_score(y_test, lr.predict(X_te)),
    }

    payload = {
        "tfidf": tfidf, "bow": bow,
        "nb_bow": nb_bow, "nb_tfidf": nb_tfidf, "lr": lr,
        "results": results,
        "y_test": y_test, "X_te": X_te, "X_te_bow": X_te_bow,
        "df": df,
        "label_map": {v: v for v in samples},
    }
    with open(MODEL_CACHE, "wb") as f:
        pickle.dump(payload, f)
    return payload

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 EmotiSense")
    st.markdown("*NLP-powered emotion detection*")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🏠 Home", "🔍 Live Demo", "📊 Model Analytics", "🔬 EDA", "⚙️ Pipeline"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("**Models Used**")
    st.markdown("• Naive Bayes (BoW)")
    st.markdown("• Naive Bayes (TF-IDF)")
    st.markdown("• Logistic Regression")
    st.markdown("---")
    st.markdown("**Tech Stack**")
    st.markdown("• Python · scikit-learn")
    st.markdown("• NLTK · Streamlit")
    st.markdown("• Plotly · Pandas")

# ── Load models ───────────────────────────────────────────────────────────────
with st.spinner("Loading models..."):
    models = load_or_train()

tfidf    = models["tfidf"]
bow      = models["bow"]
nb_bow   = models["nb_bow"]
nb_tfidf = models["nb_tfidf"]
lr       = models["lr"]
results  = models["results"]
df       = models["df"]

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div class="main-header">
        <h1>🧠 EmotiSense</h1>
        <p>Emotion Detection from Text &nbsp;·&nbsp; NLP + Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    best_acc = max(results.values())
    with col1:
        st.markdown(f"""<div class="metric-card"><h3>6</h3><p>Emotion Classes</p></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card"><h3>3</h3><p>ML Models</p></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card"><h3>{best_acc:.0%}</h3><p>Best Accuracy</p></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card"><h3>NLP</h3><p>Text Preprocessing</p></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("What This Project Does")
    st.markdown("""
    **EmotiSense** classifies text into 6 human emotions using classic NLP and machine learning.
    It demonstrates the full ML pipeline — from raw text to a deployed, interactive web app.
    """)

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Emotions Detected**")
        for emo, meta in EMOTION_META.items():
            st.markdown(f"{meta['emoji']} &nbsp; **{emo.capitalize()}**", unsafe_allow_html=True)
    with col_r:
        st.markdown("**Pipeline Steps**")
        for step in ["Text cleaning & normalization", "Stopword removal", "TF-IDF / BoW vectorization",
                     "Model training & evaluation", "Live inference interface"]:
            st.markdown(f"✅ {step}")

    st.markdown("---")
    st.info("👈 Use the sidebar to navigate between sections. Start with **🔍 Live Demo** to try it out!")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: LIVE DEMO
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Live Demo":
    st.markdown("""
    <div class="main-header">
        <h1>🔍 Live Emotion Detector</h1>
        <p>Type any sentence and see which emotion it carries</p>
    </div>
    """, unsafe_allow_html=True)

    model_choice = st.selectbox(
        "Choose Model",
        ["Logistic Regression", "Naive Bayes (TF-IDF)", "Naive Bayes (BoW)"],
        help="Logistic Regression typically performs best"
    )

    user_text = st.text_area(
        "Enter your text",
        placeholder="e.g.  I am so excited about my exam results!",
        height=120
    )

    col_btn, _ = st.columns([1, 4])
    predict_btn = col_btn.button("🔮 Detect Emotion", type="primary", use_container_width=True)

    # Example sentences
    st.markdown("**Try an example:**")
    examples = {
        "😢 Sadness": "I feel so lonely and heartbroken today",
        "😄 Joy":     "I just got my dream job offer and I am overjoyed!",
        "😠 Anger":   "I am furious about how unfairly I was treated",
        "😨 Fear":    "I am terrified about the results tomorrow",
        "❤️ Love":    "You mean everything to me, I love you so much",
        "😲 Surprise":"I cannot believe they threw me a surprise party!",
    }
    ex_cols = st.columns(3)
    for i, (label, ex_text) in enumerate(examples.items()):
        if ex_cols[i % 3].button(label, use_container_width=True):
            user_text  = ex_text
            predict_btn = True

    if predict_btn and user_text.strip():
        clean = preprocess(user_text)

        if model_choice == "Logistic Regression":
            vec   = tfidf.transform([clean])
            pred  = lr.predict(vec)[0]
            proba = lr.predict_proba(vec)[0]
            classes = lr.classes_
        elif model_choice == "Naive Bayes (TF-IDF)":
            vec   = tfidf.transform([clean])
            pred  = nb_tfidf.predict(vec)[0]
            proba = nb_tfidf.predict_proba(vec)[0]
            classes = nb_tfidf.classes_
        else:
            vec   = bow.transform([clean])
            pred  = nb_bow.predict(vec)[0]
            proba = nb_bow.predict_proba(vec)[0]
            classes = nb_bow.classes_

        meta = EMOTION_META.get(pred, {"emoji": "🤔", "color": "#667eea"})

        st.markdown(f"""
        <div class="result-box">
            <p style="color:#6b7280;font-size:0.9rem;margin:0">DETECTED EMOTION</p>
            <div class="emotion-badge" style="background:{meta['color']}22;color:{meta['color']};">
                {meta['emoji']} &nbsp; {pred.upper()}
            </div>
            <br>
            <p style="color:#374151;margin:0"><b>Input:</b> {user_text}</p>
            <p style="color:#374151;margin:0.3rem 0 0"><b>Cleaned:</b> <code>{clean}</code></p>
        </div>
        """, unsafe_allow_html=True)

        # Confidence chart
        df_proba = pd.DataFrame({
            "Emotion": [EMOTION_META.get(c, {}).get("emoji", "") + " " + c for c in classes],
            "Confidence": proba * 100,
            "Color": [EMOTION_META.get(c, {}).get("color", "#667eea") for c in classes],
        }).sort_values("Confidence", ascending=True)

        fig = px.bar(
            df_proba, x="Confidence", y="Emotion", orientation="h",
            title="Model Confidence (%)",
            color="Emotion",
            color_discrete_map={row["Emotion"]: row["Color"] for _, row in df_proba.iterrows()},
        )
        fig.update_layout(showlegend=False, height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    elif predict_btn:
        st.warning("Please enter some text first.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Analytics":
    st.markdown("""
    <div class="main-header">
        <h1>📊 Model Analytics</h1>
        <p>Compare performance across all three models</p>
    </div>
    """, unsafe_allow_html=True)

    # Accuracy comparison
    st.subheader("Accuracy Comparison")
    acc_df = pd.DataFrame({
        "Model": list(results.keys()),
        "Accuracy": [v * 100 for v in results.values()],
    })
    fig = px.bar(
        acc_df, x="Model", y="Accuracy",
        color="Accuracy", color_continuous_scale="Purples",
        text="Accuracy", range_y=[0, 100],
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(height=380, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    # Confusion matrix for best model
    st.subheader("Confusion Matrix – Logistic Regression")
    y_pred_lr = lr.predict(models["X_te"])
    y_test    = models["y_test"]
    labels    = sorted(EMOTION_META.keys())
    cm        = confusion_matrix(y_test, y_pred_lr, labels=labels)

    fig2 = px.imshow(
        cm, x=labels, y=labels, text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual"),
        title="Confusion Matrix"
    )
    fig2.update_layout(height=420)
    st.plotly_chart(fig2, use_container_width=True)

    # Classification report
    st.subheader("Classification Report – Logistic Regression")
    report = classification_report(y_test, y_pred_lr, output_dict=True)
    report_df = pd.DataFrame(report).T.drop("accuracy", errors="ignore")
    report_df = report_df[["precision", "recall", "f1-score", "support"]].round(3)
    st.dataframe(report_df.style.background_gradient(cmap="Purples", subset=["precision","recall","f1-score"]), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EDA
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 EDA":
    st.markdown("""
    <div class="main-header">
        <h1>🔬 Exploratory Data Analysis</h1>
        <p>Understanding the dataset before modeling</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Class Distribution")
        ec = df["emotion"].value_counts().reset_index()
        ec.columns = ["Emotion", "Count"]
        ec["Emoji"] = ec["Emotion"].map(lambda e: EMOTION_META.get(e, {}).get("emoji", ""))
        ec["Label"] = ec["Emoji"] + " " + ec["Emotion"]
        fig = px.pie(ec, values="Count", names="Label",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Text Length Distribution")
        df["word_count"] = df["text"].apply(lambda x: len(x.split()))
        fig2 = px.histogram(df, x="word_count", color="emotion",
                            nbins=20, barmode="overlay",
                            color_discrete_map={e: m["color"] for e, m in EMOTION_META.items()})
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Average Word Count per Emotion")
    avg_wc = df.groupby("emotion")["word_count"].mean().reset_index()
    avg_wc.columns = ["Emotion", "Avg Word Count"]
    avg_wc["Color"] = avg_wc["Emotion"].map(lambda e: EMOTION_META.get(e, {}).get("color", "#667eea"))
    fig3 = px.bar(avg_wc, x="Emotion", y="Avg Word Count",
                  color="Emotion",
                  color_discrete_map={e: EMOTION_META.get(e, {}).get("color","#667eea") for e in avg_wc["Emotion"]})
    fig3.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Sample Data")
    st.dataframe(df[["text", "emotion"]].sample(10, random_state=42), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Pipeline":
    st.markdown("""
    <div class="main-header">
        <h1>⚙️ NLP Pipeline</h1>
        <p>Watch how raw text is transformed step-by-step</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Interactive Preprocessing Visualizer")
    demo_text = st.text_input(
        "Enter text to trace through the pipeline:",
        value="I'm SO excited!!! 😊 It's been 3 days since I felt this happy."
    )

    if demo_text:
        steps, _ = preprocess_steps(demo_text)
        for step_name, step_text in steps:
            st.markdown(f"""
            <div class="step-box">
                <b style="color:#667eea">{step_name}</b><br>
                <code style="font-size:0.95rem">{step_text if step_text else "<em>empty</em>"}</code>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Pipeline Architecture")

    stages = [
        ("📥", "Raw Text Input",        "User types or pastes text"),
        ("🔡", "Lowercasing",           "Convert all characters to lowercase"),
        ("✂️",  "Punctuation Removal",   "Remove . , ! ? etc."),
        ("🔢", "Number Removal",         "Strip out all digits"),
        ("😶", "Emoji Removal",          "Keep only ASCII characters"),
        ("🛑", "Stopword Removal",       "Remove common words (the, is, a…)"),
        ("🔢", "TF-IDF Vectorization",   "Convert text to numeric feature matrix"),
        ("🤖", "Model Prediction",       "Classify using trained ML model"),
        ("📊", "Confidence Output",      "Return emotion + probability scores"),
    ]

    for i, (icon, name, desc) in enumerate(stages):
        col_a, col_b = st.columns([1, 8])
        col_a.markdown(f"<div style='font-size:2rem;text-align:center'>{icon}</div>", unsafe_allow_html=True)
        col_b.markdown(f"""
        <div class="step-box">
            <b>{i+1}. {name}</b><br>
            <span style="color:#6b7280;font-size:0.9rem">{desc}</span>
        </div>
        """, unsafe_allow_html=True)
        if i < len(stages) - 1:
            st.markdown("<div style='text-align:left;margin-left:1.5rem;color:#667eea;font-size:1.2rem'>↓</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Vectorization Techniques Compared")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Bag of Words (BoW)**")
        st.markdown("""
        - Counts raw word frequency  
        - Simple & fast  
        - Ignores word importance  
        - Works with Naive Bayes
        """)
    with col2:
        st.markdown("**TF-IDF**")
        st.markdown("""
        - Term Frequency × Inverse Document Frequency  
        - Rewards rare, informative words  
        - Penalizes very common words  
        - Better for Logistic Regression
        """)
