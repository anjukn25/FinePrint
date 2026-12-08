import streamlit as st
import torch
import os
import re
from huggingface_hub import hf_hub_download
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
import pandas as pd
import plotly.express as px


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FinePrint — Unfair Clause Detector",
    page_icon="⚖️",
    layout="wide",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #f8f9fa;
    }

    .title {
        text-align: center;
        font-size: 3rem;
        font-weight: bold;
        color: #1a1a2e;
    }

    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    .metric-box {
        background: white;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
    }

    .high {
        background-color: #ffe5e5;
        border-left: 5px solid #ff4444;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
    }

    .medium {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
    }

    .low {
        background-color: #fffde7;
        border-left: 5px solid #ffc107;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
    }

    .fair {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CONSTANTS
# ============================================================

CATEGORY_NAMES = [
    "Limitation of Liability",
    "Unilateral Change",
    "Content Removal",
    "Contract by Using",
    "Choice of Law",
    "Jurisdiction",
    "Arbitration",
    "Unilateral Termination",
]

CATEGORY_WEIGHTS = {
    0: 0.9,
    1: 0.8,
    2: 0.7,
    3: 0.6,
    4: 0.5,
    5: 0.5,
    6: 0.8,
    7: 0.7,
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def compute_risk(preds):
    if preds.sum() == 0:
        return 0.0

    total = sum(
        CATEGORY_WEIGHTS[i] * preds[i]
        for i in range(8)
    )

    risk_score = (
        total / sum(CATEGORY_WEIGHTS.values())
    ) * 100

    return round(risk_score, 2)


def assign_severity(risk):
    if risk == 0:
        return "FAIR"

    if risk <= 30:
        return "LOW"

    if risk <= 60:
        return "MEDIUM"

    return "HIGH"


# ============================================================
# LOAD LEGAL-BERT MODEL
# ============================================================

@st.cache_resource
def load_model():
    with st.spinner(
        "Loading FinePrint AI model... please wait"
    ):
        model_path = hf_hub_download(
            repo_id=(
                "anjalikn-21/"
                "fineprint-legalbert"
            ),
            filename="legal_bert_best.pt",
        )

        tokenizer = AutoTokenizer.from_pretrained(
            "nlpaueb/legal-bert-base-uncased"
        )

        model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                "nlpaueb/legal-bert-base-uncased",
                num_labels=8,
            )
        )

        model.load_state_dict(
            torch.load(
                model_path,
                map_location="cpu",
            )
        )

        model.eval()

    return tokenizer, model


# ============================================================
# APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="title">'
    "⚖️ FinePrint"
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "AI-Powered Unfair Clause Detector in "
    "Terms of Service Documents"
    "</div>",
    unsafe_allow_html=True,
)

st.markdown("---")


# ============================================================
# LOAD MODEL
# ============================================================

tokenizer, model = load_model()


# ============================================================
# WEBSITE AND REPORTING INFORMATION
# ============================================================

st.markdown(
    "### 🌐 Website and Reporting Information"
)

st.caption(
    "Provide the official website details that "
    "should later appear in the evidence report "
    "and editable complaint. These fields do not "
    "change the model prediction."
)

with st.expander(
    "Enter website and official contact details",
    expanded=True,
):
    report_col1, report_col2 = st.columns(2)

    with report_col1:
        website_name = st.text_input(
            "Website or company name",
            placeholder=(
                "Example: Example Platform"
            ),
            key="website_name",
        )

        terms_url = st.text_input(
            "Terms of Service URL",
            placeholder=(
                "https://example.com/terms"
            ),
            key="terms_url",
        )

    with report_col2:
        official_contact_email = (
            st.text_input(
                "Official support or legal email",
                placeholder="legal@example.com",
                key="official_contact_email",
            )
        )

        official_contact_page = (
            st.text_input(
                "Official contact-page URL",
                placeholder=(
                    "https://example.com/contact"
                ),
                key="official_contact_page",
            )
        )


# Save the reporting information so it can later
# be used by the complaint and PDF generators.

reporting_information = {
    "website_name": website_name.strip(),
    "terms_url": terms_url.strip(),
    "official_contact_email": (
        official_contact_email.strip()
    ),
    "official_contact_page": (
        official_contact_page.strip()
    ),
}

st.session_state[
    "reporting_information"
] = reporting_information


# Show a preview after the user enters information.

if (
    website_name
    or terms_url
    or official_contact_email
    or official_contact_page
):
    with st.expander(
        "Review saved reporting information",
        expanded=False,
    ):
        preview_col1, preview_col2 = (
            st.columns(2)
        )

        with preview_col1:
            st.write(
                "**Website:**",
                website_name
                or "Not provided",
            )

            st.write(
                "**Terms URL:**",
                terms_url
                or "Not provided",
            )

        with preview_col2:
            st.write(
                "**Contact email:**",
                official_contact_email
                or "Not provided",
            )

            st.write(
                "**Contact page:**",
                official_contact_page
                or "Not provided",
            )


# ============================================================
# TERMS OF SERVICE INPUT
# ============================================================

st.markdown(
    "### 📋 Paste Your Terms of Service"
)

col1, col2 = st.columns([2, 1])

with col1:
    text = st.text_area(
        "Paste any ToS document below:",
        height=250,
        placeholder=(
            "Paste your Terms of Service "
            "here...\n\n"
            "Example:\n"
            "We may terminate your account "
            "at any time without notice.\n"
            "By using this service you agree "
            "to all future terms..."
        ),
    )

with col2:
    st.markdown("#### 💡 How it works")

    st.info(
        "1. Enter the website and official "
        "contact details\n"
        "2. Paste the Terms of Service "
        "document\n"
        "3. Click **Analyze Document**\n"
        "4. Review potentially unfair clauses "
        "and categories"
    )

    st.markdown(
        "#### ⚠️ Unfair Categories"
    )

    for name in CATEGORY_NAMES:
        st.markdown(f"• {name}")


# ============================================================
# ANALYZE DOCUMENT
# ============================================================

if st.button(
    "🔍 Analyze Document",
    type="primary",
    use_container_width=True,
):
    if text.strip():
        sentences = [
            sentence.strip()
            for sentence in re.split(
                r"(?<=[.!?])\s+",
                text,
            )
            if len(sentence.strip()) > 10
        ]

        results = []

        progress = st.progress(
            0,
            text="Analyzing clauses...",
        )

        for idx, sentence in enumerate(
            sentences
        ):
            clean = preprocess_text(sentence)

            encoded_input = tokenizer(
                clean,
                max_length=128,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            with torch.no_grad():
                logits = model(
                    **encoded_input
                ).logits

                probabilities = (
                    torch.sigmoid(logits)
                    .numpy()
                )

                predictions = (
                    probabilities > 0.5
                ).astype(int)[0]

            risk = compute_risk(
                predictions
            )

            badge = assign_severity(
                risk
            )

            flagged_categories = [
                CATEGORY_NAMES[label_id]
                for label_id in range(8)
                if predictions[label_id] == 1
            ]

            verdict = (
                "UNFAIR"
                if predictions.sum() > 0
                else "FAIR"
            )

            results.append(
                (
                    sentence,
                    verdict,
                    risk,
                    badge,
                    flagged_categories,
                )
            )

            progress.progress(
                (idx + 1) / len(sentences),
                text=(
                    f"Analyzing clause "
                    f"{idx + 1} of "
                    f"{len(sentences)}..."
                ),
            )

        progress.empty()


        # ====================================================
        # DOCUMENT SUMMARY
        # ====================================================

        st.markdown("---")
        st.markdown(
            "### 📊 Document Summary"
        )

        total = len(results)

        unfair = sum(
            1
            for result in results
            if result[1] == "UNFAIR"
        )

        fair = total - unfair

        average_risk = round(
            sum(
                result[2]
                for result in results
            ) / total,
            2,
        )

        document_badge = assign_severity(
            average_risk
        )

        summary_col1, summary_col2, \
            summary_col3, summary_col4 = (
                st.columns(4)
            )

        summary_col1.metric(
            "Total Sentences",
            total,
        )

        summary_col2.metric(
            "Unfair Clauses",
            unfair,
            delta=(
                f"{round(unfair / total * 100)}%"
                " of document"
            ),
            delta_color="inverse",
        )

        summary_col3.metric(
            "Fair Sentences",
            fair,
        )

        summary_col4.metric(
            "Overall Risk Score",
            f"{average_risk}%",
            delta=document_badge,
        )


        # ====================================================
        # DOCUMENT SEVERITY
        # ====================================================

        badge_colors = {
            "FAIR": "🟢",
            "LOW": "🟡",
            "MEDIUM": "🟠",
            "HIGH": "🔴",
        }

        st.markdown(
            "### Document Severity: "
            f"{badge_colors[document_badge]} "
            f"**{document_badge}**"
        )


        # ====================================================
        # CATEGORY CHART
        # ====================================================

        from collections import Counter

        category_counts = Counter()

        for (
            _,
            _,
            _,
            _,
            flagged_categories,
        ) in results:
            for category in flagged_categories:
                category_counts[
                    category
                ] += 1

        if category_counts:
            st.markdown(
                "### 📈 Unfair Category Breakdown"
            )

            chart_dataframe = pd.DataFrame(
                category_counts.items(),
                columns=[
                    "Category",
                    "Count",
                ],
            )

            chart_dataframe = (
                chart_dataframe.sort_values(
                    "Count",
                    ascending=True,
                )
            )

            figure = px.bar(
                chart_dataframe,
                x="Count",
                y="Category",
                orientation="h",
                color="Count",
                color_continuous_scale=(
                    "Reds"
                ),
                title=(
                    "Which Unfair Categories "
                    "Were Found?"
                ),
            )

            figure.update_layout(
                showlegend=False,
                height=350,
            )

            st.plotly_chart(
                figure,
                use_container_width=True,
            )


        # ====================================================
        # CLAUSE-BY-CLAUSE RESULTS
        # ====================================================

        st.markdown(
            "### 🔍 Clause-by-Clause Analysis"
        )

        for (
            sentence,
            verdict,
            risk,
            badge,
            flagged_categories,
        ) in results:
            categories_text = (
                ", ".join(flagged_categories)
                if flagged_categories
                else "None"
            )

            icon = {
                "HIGH": "🔴",
                "MEDIUM": "🟠",
                "LOW": "🟡",
                "FAIR": "🟢",
            }[badge]

            css_class = badge.lower()

            st.markdown(
                f"""
                <div class="{css_class}">
                    <strong>
                        {icon}
                        [{badge}]
                        {verdict}
                    </strong>
                    <br>
                    {sentence}
                    <br>
                    <small>
                        Risk: {risk}% |
                        Categories:
                        {categories_text}
                    </small>
                </div>
                """,
                unsafe_allow_html=True,
            )


        # ====================================================
        # DOWNLOAD CSV RESULTS
        # ====================================================

        st.markdown("---")
        st.markdown(
            "### 💾 Download Results"
        )

        results_dataframe = pd.DataFrame(
            results,
            columns=[
                "Sentence",
                "Verdict",
                "Risk%",
                "Severity",
                "Categories",
            ],
        )

        results_dataframe[
            "Categories"
        ] = results_dataframe[
            "Categories"
        ].apply(
            lambda categories: ", ".join(
                categories
            )
        )

        csv_data = (
            results_dataframe.to_csv(
                index=False
            )
        )

        st.download_button(
            label=(
                "📥 Download Analysis as CSV"
            ),
            data=csv_data,
            file_name=(
                "fineprint_analysis.csv"
            ),
            mime="text/csv",
            use_container_width=True,
        )

    else:
        st.warning(
            "⚠️ Please paste a Terms of "
            "Service document to analyze."
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    "<center>"
    "Built with Legal-BERT | "
    "UNFAIR-ToS Dataset | "
    "Test Micro F1: 80.22%"
    "</center>",
    unsafe_allow_html=True,
)
