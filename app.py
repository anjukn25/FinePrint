
import streamlit as st
import torch
import os
import re
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import plotly.express as px

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="FinePrint — Unfair Clause Detector",
    page_icon="⚖️",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
.main { background-color: #f8f9fa; }
.title { text-align: center; font-size: 3rem; font-weight: bold; color: #1a1a2e; }
.subtitle { text-align: center; color: #666; font-size: 1.1rem; margin-bottom: 2rem; }
.metric-box { background: white; border-radius: 10px; padding: 20px; text-align: center; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
.high { background-color: #ffe5e5; border-left: 5px solid #ff4444; padding: 10px; border-radius: 5px; margin: 5px 0; }
.medium { background-color: #fff3e0; border-left: 5px solid #ff9800; padding: 10px; border-radius: 5px; margin: 5px 0; }
.low { background-color: #fffde7; border-left: 5px solid #ffc107; padding: 10px; border-radius: 5px; margin: 5px 0; }
.fair { background-color: #e8f5e9; border-left: 5px solid #4caf50; padding: 10px; border-radius: 5px; margin: 5px 0; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────
CATEGORY_NAMES = [
    "Limitation of Liability", "Unilateral Change", "Content Removal",
    "Contract by Using", "Choice of Law", "Jurisdiction",
    "Arbitration", "Unilateral Termination"
]
CATEGORY_WEIGHTS = {0:0.9, 1:0.8, 2:0.7, 3:0.6, 4:0.5, 5:0.5, 6:0.8, 7:0.7}

# ── Helper Functions ──────────────────────────────────────────
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def compute_risk(preds):
    if preds.sum() == 0:
        return 0.0
    total = sum(CATEGORY_WEIGHTS[i] * preds[i] for i in range(8))
    return round((total / sum(CATEGORY_WEIGHTS.values())) * 100, 2)

def assign_severity(risk):
    if risk == 0:
        return "FAIR"
    elif risk <= 30:
        return "LOW"
    elif risk <= 60:
        return "MEDIUM"
    else:
        return "HIGH"

# ── Load Model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with st.spinner("Loading FinePrint AI model... please wait"):
        model_path = hf_hub_download(
            repo_id="anjalikn-21/fineprint-legalbert",
            filename="legal_bert_best.pt"
        )
        tokenizer = AutoTokenizer.from_pretrained("nlpaueb/legal-bert-base-uncased")
        model = AutoModelForSequenceClassification.from_pretrained(
            "nlpaueb/legal-bert-base-uncased", num_labels=8
        )
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
    return tokenizer, model

# ── Header ────────────────────────────────────────────────────
st.markdown('<div class="title">⚖️ FinePrint</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Unfair Clause Detector in Terms of Service Documents</div>', unsafe_allow_html=True)
st.markdown("---")

# ── Load Model ────────────────────────────────────────────────
tokenizer, model = load_model()

# ── Input Section ─────────────────────────────────────────────
st.markdown("### 📋 Paste Your Terms of Service")
col1, col2 = st.columns([2, 1])

with col1:
    text = st.text_area(
        "Paste any ToS document below:",
        height=250,
        placeholder="Paste your Terms of Service here...\n\nExample:\nWe may terminate your account at any time without notice.\nBy using this service you agree to all future terms..."
    )

with col2:
    st.markdown("#### 💡 How it works")
    st.info("1. Paste your ToS document\n2. Click **Analyze**\n3. See which clauses are unfair\n4. Check Risk Score & Categories")
    st.markdown("#### ⚠️ Unfair Categories")
    for name in CATEGORY_NAMES:
        st.markdown(f"• {name}")

# ── Analyze Button ────────────────────────────────────────────
if st.button("🔍 Analyze Document", type="primary", use_container_width=True):
    if text.strip():
        sentences = [
            s.strip()
            for s in re.split(r'(?<=[.!?])\s+', text)
            if len(s.strip()) > 10
        ]

        results = []
        progress = st.progress(0, text="Analyzing clauses...")

        for idx, sentence in enumerate(sentences):
            clean = preprocess_text(sentence)
            enc = tokenizer(
                clean,
                max_length=128,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )

            with torch.no_grad():
                logits = model(**enc).logits
                probabilities = torch.sigmoid(logits).cpu().numpy()[0]
                st.write("ACTUAL PROBABILITIES:", probabilities.tolist()) st.write("ACTUAL PREDICTIONS:", preds.tolist())

            # Display probability scores
            st.write("### Model Probability Scores")
            for category, score in zip(CATEGORY_NAMES, probabilities):
                st.write(f"{category}: {score * 100:.2f}%")

            risk = compute_risk(preds)
            badge = assign_severity(risk)
            flagged = [
                CATEGORY_NAMES[j]
                for j in range(8)
                if preds[j] == 1
            ]
            verdict = "UNFAIR" if preds.sum() > 0 else "FAIR"

            # ── DEBUG OUTPUT ──────────────────────────────────
            st.write("### Debug Information")
            st.write("DEBUG - Predictions:", preds)
            st.write("DEBUG - Number of flagged categories:", preds.sum())
            st.write("DEBUG - Verdict:", verdict)
            # ── END DEBUG OUTPUT ──────────────────────────────

            results.append((sentence, verdict, risk, badge, flagged))

            progress.progress(
                (idx + 1) / len(sentences),
                text=f"Analyzing clause {idx+1} of {len(sentences)}..."
            )

        progress.empty()

        # ── Summary Metrics ───────────────────────────────────
        st.markdown("---")
        st.markdown("### 📊 Document Summary")

        total = len(results)
        unfair = sum(1 for r in results if r[1] == "UNFAIR")
        fair = total - unfair
        avg_risk = round(sum(r[2] for r in results) / total, 2)
        doc_badge = assign_severity(avg_risk)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Sentences", total)
        col2.metric("Unfair Clauses", unfair, delta=f"{round(unfair/total*100)}% of doc", delta_color="inverse")
        col3.metric("Fair Sentences", fair)
        col4.metric("Overall Risk Score", f"{avg_risk}%", delta=doc_badge)

        # ── Risk Badge ────────────────────────────────────────
        badge_colors = {"FAIR":"🟢","LOW":"🟡","MEDIUM":"🟠","HIGH":"🔴"}
        st.markdown(f"### Document Severity: {badge_colors[doc_badge]} **{doc_badge}**")

        # ── Category Chart ────────────────────────────────────
        from collections import Counter
        cat_counts = Counter()

        for _, _, _, _, flagged in results:
            for cat in flagged:
                cat_counts[cat] += 1

        if cat_counts:
            st.markdown("### 📈 Unfair Category Breakdown")
            df_chart = pd.DataFrame(
                cat_counts.items(),
                columns=["Category", "Count"]
            )
            df_chart = df_chart.sort_values("Count", ascending=True)

            fig = px.bar(
                df_chart,
                x="Count",
                y="Category",
                orientation="h",
                color="Count",
                color_continuous_scale="Reds",
                title="Which Unfair Categories Were Found?"
            )
            fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig, use_container_width=True)

        # ── Clause by Clause ──────────────────────────────────
        st.markdown("### 🔍 Clause-by-Clause Analysis")

        for sentence, verdict, risk, badge, flagged in results:
            cats = ", ".join(flagged) if flagged else "None"
            icon = {"HIGH":"🔴","MEDIUM":"🟠","LOW":"🟡","FAIR":"🟢"}[badge]
            css_class = badge.lower()

            st.markdown(f"""
            <div class="{css_class}">
                <strong>{icon} [{badge}] {verdict}</strong><br>
                {sentence}<br>
                <small>Risk: {risk}% | Categories: {cats}</small>
            </div>
            """, unsafe_allow_html=True)

        # ── Download Results ──────────────────────────────────
        st.markdown("---")
        st.markdown("### 💾 Download Results")

        df_results = pd.DataFrame(
            results,
            columns=["Sentence","Verdict","Risk%","Severity","Categories"]
        )
        df_results["Categories"] = df_results["Categories"].apply(
            lambda x: ", ".join(x)
        )

        csv = df_results.to_csv(index=False)

        st.download_button(
            label="📥 Download Analysis as CSV",
            data=csv,
            file_name="fineprint_analysis.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:
        st.warning("⚠️ Please paste a ToS document to analyze.")

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<center>Built with Legal-BERT | UNFAIR-ToS Dataset | Test Micro F1: 80.22%</center>", unsafe_allow_html=True)
