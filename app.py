import streamlit as st
import torch
import re
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import plotly.express as px
from collections import Counter
import numpy as np

st.set_page_config(page_title="FinePrint — Unfair Clause Detector", page_icon="📜", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #020617 0%, #0f172a 40%, #1e1b4b 70%, #0f0c29 100%);
    min-height: 100vh;
}
[data-testid="stHeader"] { background: transparent; }
p, div, span, label, h1, h2, h3, h4, li { color: #ffffff !important; }
[data-testid="stTextArea"] textarea {
    background: rgba(255,255,255,0.92) !important;
    border: 2px solid rgba(167,139,250,0.6) !important;
    border-radius: 14px !important;
    color: #0f0c29 !important;
    font-size: 14px !important;
    padding: 14px !important;
}
[data-testid="stTextArea"] label { color: #ffffff !important; font-weight: 600 !important; font-size: 15px !important; }
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 16px; padding: 18px;
}
[data-testid="stMetricValue"] { color: #e9d5ff !important; font-weight: 800 !important; font-size: 2rem !important; }
[data-testid="stMetricLabel"] { color: #ffffff !important; font-weight: 600 !important; }
[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #6d28d9 0%, #9333ea 100%) !important;
    border: none !important; border-radius: 14px !important;
    font-weight: 700 !important; font-size: 17px !important;
    box-shadow: 0 6px 25px rgba(109,40,217,0.6) !important;
    color: white !important; padding: 14px !important;
}
[data-testid="baseButton-secondary"] {
    background: rgba(255,255,255,0.08) !important;
    border: 2px solid rgba(255,255,255,0.3) !important;
    border-radius: 14px !important; color: #ffffff !important; font-weight: 600 !important;
}
[data-testid="stAlert"] {
    background: rgba(234,179,8,0.12) !important;
    border: 1px solid rgba(234,179,8,0.4) !important;
    border-radius: 12px !important; color: #ffffff !important;
}
hr { border-color: rgba(255,255,255,0.12) !important; }
.card-high { background: rgba(239,68,68,0.15); border: 1px solid rgba(239,68,68,0.5); border-left: 5px solid #ef4444; border-radius: 14px; padding: 18px 22px; margin: 10px 0; }
.card-medium { background: rgba(249,115,22,0.15); border: 1px solid rgba(249,115,22,0.5); border-left: 5px solid #f97316; border-radius: 14px; padding: 18px 22px; margin: 10px 0; }
.card-low { background: rgba(234,179,8,0.15); border: 1px solid rgba(234,179,8,0.5); border-left: 5px solid #eab308; border-radius: 14px; padding: 18px 22px; margin: 10px 0; }
.card-fair { background: rgba(34,197,94,0.15); border: 1px solid rgba(34,197,94,0.5); border-left: 5px solid #22c55e; border-radius: 14px; padding: 18px 22px; margin: 10px 0; }
.card-verdict { font-weight: 700; font-size: 15px; color: #ffffff !important; margin-bottom: 8px; }
.card-sentence { font-size: 14px; color: #e2e8f0 !important; margin-bottom: 8px; line-height: 1.6; }
.card-meta { font-size: 12px; color: #cbd5e1 !important; }
.conf-bar-wrap { margin-top: 8px; }
.conf-row { display: flex; align-items: center; gap: 8px; margin: 3px 0; font-size: 11px; color: #cbd5e1 !important; }
.conf-bar-bg { flex: 1; height: 6px; background: rgba(255,255,255,0.1); border-radius: 3px; overflow: hidden; }
.conf-bar-fill { height: 100%; border-radius: 3px; background: linear-gradient(90deg, #7c3aed, #a855f7); }
.info-panel {
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 16px; padding: 20px 22px; margin-bottom: 16px;
}
.info-title { color: #ffffff !important; font-weight: 700; font-size: 15px; margin-bottom: 14px; }
.info-step {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 10px; color: #ffffff !important;
    font-size: 13px; padding: 10px 14px; margin: 7px 0;
    display: flex; align-items: center; gap: 10px;
}
.step-num {
    background: #7c3aed; color: white !important;
    width: 24px; height: 24px; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 12px; font-weight: 700; flex-shrink: 0;
}
.bullet-item {
    display: flex; align-items: center; gap: 10px;
    padding: 7px 0; border-bottom: 1px solid rgba(255,255,255,0.08);
    font-size: 13px; color: #ffffff !important;
}
.bullet-item:last-child { border-bottom: none; }
.bullet-dot { width: 7px; height: 7px; border-radius: 50%; background: #a855f7; flex-shrink: 0; }
.section-label {
    color: #ffffff !important; font-weight: 700; font-size: 18px;
    margin: 24px 0 12px 0; padding-bottom: 8px;
    border-bottom: 1px solid rgba(255,255,255,0.15);
}
.footer {
    text-align: center; color: rgba(255,255,255,0.45) !important;
    font-size: 13px; padding: 24px; margin-top: 20px;
    border-top: 1px solid rgba(255,255,255,0.1);
}
</style>
""", unsafe_allow_html=True)

CATEGORY_NAMES = [
    "Limitation of Liability", "Unilateral Change", "Content Removal",
    "Contract by Using", "Choice of Law", "Jurisdiction",
    "Arbitration", "Unilateral Termination"
]
CATEGORY_WEIGHTS = {0:0.9, 1:0.8, 2:0.7, 3:0.6, 4:0.5, 5:0.5, 6:0.8, 7:0.7}
CATEGORY_ICONS = ["⚖️","✏️","🗑️","📝","🌍","🏛️","🔒","❌"]
THRESHOLD = 0.25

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

# ── HEADER ────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 40px 0 20px 0;'>
    <div style='display:inline-block; margin-bottom:12px;'>
        <svg width="80" height="80" viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect x="14" y="8" width="40" height="52" rx="6" fill="rgba(109,40,217,0.25)" stroke="rgba(167,139,250,0.75)" stroke-width="1.8"/>
          <path d="M42 8 L54 20 L42 20 Z" fill="rgba(109,40,217,0.5)" stroke="rgba(167,139,250,0.75)" stroke-width="1.5"/>
          <line x1="22" y1="28" x2="46" y2="28" stroke="rgba(196,181,253,0.7)" stroke-width="2" stroke-linecap="round"/>
          <line x1="22" y1="36" x2="46" y2="36" stroke="rgba(196,181,253,0.7)" stroke-width="2" stroke-linecap="round"/>
          <line x1="22" y1="44" x2="36" y2="44" stroke="rgba(196,181,253,0.7)" stroke-width="2" stroke-linecap="round"/>
          <circle cx="55" cy="55" r="16" fill="rgba(88,28,220,0.35)" stroke="#a855f7" stroke-width="2"/>
          <circle cx="55" cy="55" r="9" fill="none" stroke="#c084fc" stroke-width="2.2"/>
          <line x1="62" y1="62" x2="70" y2="70" stroke="#a855f7" stroke-width="3" stroke-linecap="round"/>
          <circle cx="52" cy="16" r="5" fill="#ef4444" stroke="#fca5a5" stroke-width="1.2"/>
          <text x="52" y="20" text-anchor="middle" font-size="7" fill="white" font-weight="bold">!</text>
        </svg>
    </div>
    <h1 style='font-size:3.8rem; font-weight:900;
        background: linear-gradient(135deg, #f0abfc, #818cf8, #67e8f9);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
        margin:8px 0 4px 0; letter-spacing:-1px;'>FinePrint</h1>
    <p style='color:#ffffff; font-size:1.1rem; margin:0; font-weight:500;'>
        Detect Unfair Clauses in Terms of Service using Legal-BERT AI
    </p>
    <p style='color:rgba(255,255,255,0.5); font-size:0.9rem; margin-top:6px;'>
        Fine-tuned on UNFAIR-ToS Dataset &nbsp;•&nbsp; Test Micro F1: <strong style="color:#d8b4fe;">80.22%</strong>
    </p>
</div><hr>
""", unsafe_allow_html=True)

tokenizer, model = load_model()

col1, col2 = st.columns([3, 2])

with col1:
    st.markdown('<div class="section-label">📋 Paste Your Terms of Service Document</div>', unsafe_allow_html=True)
    text = st.text_area("", height=280,
        placeholder="Paste your Terms of Service here...\n\nExample:\nWe may terminate your account at any time without notice.\nBy using this service you agree to all future terms and conditions.\nAll disputes must be resolved through binding arbitration only.")

with col2:
    st.markdown("""
    <div class="info-panel">
        <div class="info-title">💡 How It Works</div>
        <div class="info-step"><span class="step-num">1</span> Paste your ToS document in the text box</div>
        <div class="info-step"><span class="step-num">2</span> Click the Analyze Document button</div>
        <div class="info-step"><span class="step-num">3</span> See verdict for each clause</div>
        <div class="info-step"><span class="step-num">4</span> Download your results as CSV</div>
    </div>
    """, unsafe_allow_html=True)

    bullets = ""
    for i, name in enumerate(CATEGORY_NAMES):
        bullets += f'<div class="bullet-item"><span class="bullet-dot"></span>{CATEGORY_ICONS[i]}&nbsp; {name}</div>'
    st.markdown(f"""
    <div class="info-panel">
        <div class="info-title">⚠️ 8 Unfair Clause Categories</div>
        {bullets}
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔍  Analyze Document", type="primary", use_container_width=True):
    if text.strip():
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 10]
        results = []
        progress = st.progress(0, text="Analyzing clauses...")

        for idx, sentence in enumerate(sentences):
            clean = preprocess_text(sentence)
            enc = tokenizer(clean, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
            with torch.no_grad():
                logits = model(**enc).logits
                scores = torch.sigmoid(logits).numpy()[0]      # confidence scores 0–1
            preds = (scores > THRESHOLD).astype(int)
            risk = compute_risk(preds)
            badge = assign_severity(risk)
            flagged = [CATEGORY_NAMES[j] for j in range(8) if preds[j] == 1]
            verdict = "UNFAIR" if preds.sum() > 0 else "FAIR"
            results.append((sentence, verdict, risk, badge, flagged, scores))
            progress.progress((idx+1)/len(sentences), text=f"Analyzing clause {idx+1} of {len(sentences)}...")
        progress.empty()

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">📊 Document Summary</div>', unsafe_allow_html=True)
        total = len(results)
        unfair = sum(1 for r in results if r[1] == "UNFAIR")
        fair = total - unfair
        avg_risk = round(sum(r[2] for r in results) / total, 2)
        doc_badge = assign_severity(avg_risk)
        badge_colors = {"FAIR":"🟢","LOW":"🟡","MEDIUM":"🟠","HIGH":"🔴"}

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Sentences", total)
        c2.metric("Unfair Clauses", unfair)
        c3.metric("Fair Sentences", fair)
        c4.metric("Overall Risk", f"{avg_risk}%")
        st.markdown(f"<h3 style='color:#ffffff; margin-top:10px;'>Document Severity: {badge_colors[doc_badge]} {doc_badge}</h3>", unsafe_allow_html=True)

        cat_counts = Counter()
        for _, _, _, _, flagged, _ in results:
            for cat in flagged: cat_counts[cat] += 1
        if cat_counts:
            st.markdown('<div class="section-label">📈 Unfair Category Breakdown</div>', unsafe_allow_html=True)
            df_chart = pd.DataFrame(cat_counts.items(), columns=["Category","Count"]).sort_values("Count")
            fig = px.bar(df_chart, x="Count", y="Category", orientation="h",
                        color="Count", color_continuous_scale="Purples")
            fig.update_layout(showlegend=False, height=350,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#ffffff",
                xaxis=dict(gridcolor="rgba(255,255,255,0.1)", color="#ffffff"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.1)", color="#ffffff"))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-label">🔍 Clause-by-Clause Analysis</div>', unsafe_allow_html=True)
        for sentence, verdict, risk, badge, flagged, scores in results:
            cats = ", ".join(flagged) if flagged else "None"
            icon = {"HIGH":"🔴","MEDIUM":"🟠","LOW":"🟡","FAIR":"🟢"}[badge]
            css_class = f"card-{badge.lower()}"

            # Build confidence bars for top 3 categories
            top3_idx = np.argsort(scores)[::-1][:3]
            conf_html = '<div class="conf-bar-wrap">'
            for j in top3_idx:
                pct = int(scores[j] * 100)
                conf_html += f'''<div class="conf-row">
                    <span style="width:140px;flex-shrink:0">{CATEGORY_ICONS[j]} {CATEGORY_NAMES[j]}</span>
                    <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{pct}%"></div></div>
                    <span style="width:36px;text-align:right">{pct}%</span>
                </div>'''
            conf_html += '</div>'

            st.markdown(f"""
            <div class="{css_class}">
                <div class="card-verdict">{icon} &nbsp;[{badge}] — {verdict}</div>
                <div class="card-sentence">{sentence}</div>
                <div class="card-meta">📊 Risk: {risk}% &nbsp;&nbsp;|&nbsp;&nbsp; 🏷️ Categories: {cats}</div>
                {conf_html}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<hr>", unsafe_allow_html=True)
        df_results = pd.DataFrame(
            [(s, v, r, b, ", ".join(f)) for s, v, r, b, f, _ in results],
            columns=["Sentence","Verdict","Risk%","Severity","Categories"]
        )
        st.download_button("📥  Download Full Analysis as CSV", df_results.to_csv(index=False),
                          "fineprint_analysis.csv", "text/csv", use_container_width=True)
    else:
        st.warning("⚠️  Please paste a Terms of Service document to analyze.")

st.markdown("""
<div class="footer">
    📜 FinePrint &nbsp;•&nbsp; Built with Legal-BERT &nbsp;•&nbsp; UNFAIR-ToS Dataset (LexGLUE) &nbsp;•&nbsp; Test Micro F1: 80.22%
</div>
""", unsafe_allow_html=True)
