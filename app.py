import streamlit as st
import torch
import re
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import plotly.express as px
from collections import Counter

st.set_page_config(page_title="FinePrint — Unfair Clause Detector", page_icon="⚖️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #1a0533 0%, #16213e 50%, #0f0c29 100%);
    min-height: 100vh;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #1a0533; }

/* Main text */
h1, h2, h3, h4, p, label, .stMarkdown { color: #e0d7ff !important; }

/* Metric boxes */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 15px;
    backdrop-filter: blur(10px);
}
[data-testid="stMetricValue"] { color: #c084fc !important; font-weight: 700; }
[data-testid="stMetricLabel"] { color: #a78bfa !important; }

/* Text area */
[data-testid="stTextArea"] textarea {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(167,139,250,0.3) !important;
    border-radius: 12px !important;
    color: #e0d7ff !important;
    font-size: 14px;
}

/* Analyze button */
[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #7c3aed, #a855f7) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 16px !important;
    padding: 12px !important;
    letter-spacing: 1px !important;
    box-shadow: 0 4px 20px rgba(124,58,237,0.5) !important;
    transition: all 0.3s ease !important;
}

/* Download button */
[data-testid="baseButton-secondary"] {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(167,139,250,0.4) !important;
    border-radius: 12px !important;
    color: #c084fc !important;
    font-weight: 600 !important;
}

/* Info box */
[data-testid="stInfo"] {
    background: rgba(124,58,237,0.15) !important;
    border: 1px solid rgba(167,139,250,0.3) !important;
    border-radius: 12px !important;
    color: #e0d7ff !important;
}

/* Progress bar */
[data-testid="stProgressBar"] > div { background: #7c3aed !important; }

/* Divider */
hr { border-color: rgba(167,139,250,0.2) !important; }

/* Clause cards */
.card-high {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(239,68,68,0.05));
    border: 1px solid rgba(239,68,68,0.4);
    border-left: 4px solid #ef4444;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
    backdrop-filter: blur(5px);
}
.card-medium {
    background: linear-gradient(135deg, rgba(249,115,22,0.15), rgba(249,115,22,0.05));
    border: 1px solid rgba(249,115,22,0.4);
    border-left: 4px solid #f97316;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
    backdrop-filter: blur(5px);
}
.card-low {
    background: linear-gradient(135deg, rgba(234,179,8,0.15), rgba(234,179,8,0.05));
    border: 1px solid rgba(234,179,8,0.4);
    border-left: 4px solid #eab308;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
    backdrop-filter: blur(5px);
}
.card-fair {
    background: linear-gradient(135deg, rgba(34,197,94,0.15), rgba(34,197,94,0.05));
    border: 1px solid rgba(34,197,94,0.4);
    border-left: 4px solid #22c55e;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
    backdrop-filter: blur(5px);
}
.card-title { font-weight: 700; font-size: 15px; color: #e0d7ff; margin-bottom: 6px; }
.card-text { font-size: 14px; color: #c4b5fd; margin-bottom: 6px; }
.card-meta { font-size: 12px; color: #9ca3af; }

/* Section headers */
.section-header {
    background: linear-gradient(135deg, rgba(124,58,237,0.2), rgba(168,85,247,0.1));
    border: 1px solid rgba(167,139,250,0.2);
    border-radius: 12px;
    padding: 12px 20px;
    margin: 20px 0 15px 0;
    color: #c084fc !important;
    font-weight: 700;
    font-size: 18px;
}

/* Footer */
.footer {
    text-align: center;
    color: #6b7280;
    font-size: 13px;
    padding: 20px;
    border-top: 1px solid rgba(167,139,250,0.1);
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)

CATEGORY_NAMES = [
    "Limitation of Liability", "Unilateral Change", "Content Removal",
    "Contract by Using", "Choice of Law", "Jurisdiction",
    "Arbitration", "Unilateral Termination"
]
CATEGORY_WEIGHTS = {0:0.9, 1:0.8, 2:0.7, 3:0.6, 4:0.5, 5:0.5, 6:0.8, 7:0.7}

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def compute_risk(preds):
    if preds.sum() == 0: return 0.0
    total = sum(CATEGORY_WEIGHTS[i] * preds[i] for i in range(8))
    return round((total / sum(CATEGORY_WEIGHTS.values())) * 100, 2)

def assign_severity(risk):
    if risk == 0: return "FAIR"
    elif risk <= 30: return "LOW"
    elif risk <= 60: return "MEDIUM"
    else: return "HIGH"

@st.cache_resource
def load_model():
    model_path = hf_hub_download(repo_id="anjalikn-21/fineprint-legalbert", filename="legal_bert_best.pt")
    tokenizer = AutoTokenizer.from_pretrained("nlpaueb/legal-bert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained("nlpaueb/legal-bert-base-uncased", num_labels=8)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return tokenizer, model

# Header
st.markdown("""
<div style='text-align:center; padding: 30px 0 10px 0;'>
    <div style='font-size: 3.5rem; margin-bottom: 5px;'>⚖️</div>
    <h1 style='font-size: 3rem; font-weight: 800; background: linear-gradient(135deg, #c084fc, #818cf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0;'>FinePrint</h1>
    <p style='color: #9ca3af; font-size: 1.1rem; margin-top: 8px;'>AI-Powered Unfair Clause Detector in Terms of Service Documents</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

tokenizer, model = load_model()

col1, col2 = st.columns([2, 1])
with col1:
    st.markdown('<div class="section-header">📋 Paste Your Terms of Service</div>', unsafe_allow_html=True)
    text = st.text_area("", height=250,
        placeholder="Paste your Terms of Service here...\n\nExample:\nWe may terminate your account at any time without notice.\nBy using this service you agree to all future terms...")

with col2:
    st.markdown('<div class="section-header">💡 How It Works</div>', unsafe_allow_html=True)
    st.info("1. Paste your ToS document\n2. Click **Analyze Document**\n3. See which clauses are unfair\n4. Download your results as CSV")
    st.markdown('<div class="section-header">⚠️ Unfair Categories</div>', unsafe_allow_html=True)
    for name in CATEGORY_NAMES:
        st.markdown(f"<p style='color:#c4b5fd; margin:4px 0;'>• {name}</p>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔍 Analyze Document", type="primary", use_container_width=True):
    if text.strip():
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 10]
        results = []
        progress = st.progress(0, text="Analyzing clauses...")
        for idx, sentence in enumerate(sentences):
            clean = preprocess_text(sentence)
            enc = tokenizer(clean, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
            with torch.no_grad():
                logits = model(**enc).logits
                preds = (torch.sigmoid(logits).numpy() > 0.5).astype(int)[0]
            risk = compute_risk(preds)
            badge = assign_severity(risk)
            flagged = [CATEGORY_NAMES[j] for j in range(8) if preds[j] == 1]
            verdict = "UNFAIR" if preds.sum() > 0 else "FAIR"
            results.append((sentence, verdict, risk, badge, flagged))
            progress.progress((idx + 1) / len(sentences), text=f"Analyzing clause {idx+1} of {len(sentences)}...")
        progress.empty()

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">📊 Document Summary</div>', unsafe_allow_html=True)

        total = len(results)
        unfair = sum(1 for r in results if r[1] == "UNFAIR")
        fair = total - unfair
        avg_risk = round(sum(r[2] for r in results) / total, 2)
        doc_badge = assign_severity(avg_risk)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Sentences", total)
        c2.metric("Unfair Clauses", unfair)
        c3.metric("Fair Sentences", fair)
        c4.metric("Overall Risk", f"{avg_risk}%")

        badge_colors = {"FAIR":"🟢","LOW":"🟡","MEDIUM":"🟠","HIGH":"🔴"}
        st.markdown(f"<h3 style='color:#c084fc;'>Document Severity: {badge_colors[doc_badge]} {doc_badge}</h3>", unsafe_allow_html=True)

        cat_counts = Counter()
        for _, _, _, _, flagged in results:
            for cat in flagged:
                cat_counts[cat] += 1

        if cat_counts:
            st.markdown('<div class="section-header">📈 Unfair Category Breakdown</div>', unsafe_allow_html=True)
            df_chart = pd.DataFrame(cat_counts.items(), columns=["Category", "Count"]).sort_values("Count")
            fig = px.bar(df_chart, x="Count", y="Category", orientation="h",
                        color="Count", color_continuous_scale="Purples")
            fig.update_layout(
                showlegend=False, height=350,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e0d7ff",
                xaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.1)")
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-header">🔍 Clause-by-Clause Analysis</div>', unsafe_allow_html=True)
        for sentence, verdict, risk, badge, flagged in results:
            cats = ", ".join(flagged) if flagged else "None"
            icon = {"HIGH":"🔴","MEDIUM":"🟠","LOW":"🟡","FAIR":"🟢"}[badge]
            css_class = f"card-{badge.lower()}"
            st.markdown(f"""
            <div class="{css_class}">
                <div class="card-title">{icon} [{badge}] — {verdict}</div>
                <div class="card-text">{sentence}</div>
                <div class="card-meta">Risk: {risk}% &nbsp;|&nbsp; Categories: {cats}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<hr>", unsafe_allow_html=True)
        df_results = pd.DataFrame(results, columns=["Sentence","Verdict","Risk%","Severity","Categories"])
        df_results["Categories"] = df_results["Categories"].apply(lambda x: ", ".join(x))
        st.download_button("📥 Download Analysis as CSV", df_results.to_csv(index=False),
                          "fineprint_analysis.csv", "text/csv", use_container_width=True)
    else:
        st.warning("Please paste a ToS document to analyze.")

st.markdown('<div class="footer">Built with Legal-BERT &nbsp;|&nbsp; UNFAIR-ToS Dataset &nbsp;|&nbsp; Test Micro F1: 80.22%</div>', unsafe_allow_html=True)
