import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HF_REPO = "sobnom001/moodlens-distilbert"
SEED = 42

st.set_page_config(
    page_title="MoodLens — Mental Health Text Classifier",
    page_icon="🧠",
    layout="centered",
)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_file(filename: str) -> Path | None:
    for candidate in [Path(filename), Path("models") / filename]:
        if candidate.exists():
            return candidate
    matches = [p for p in Path(".").rglob(filename) if "venv" not in p.parts]
    return matches[0] if matches else None


@st.cache_resource(show_spinner="Loading fine-tuned DistilBERT model...")
def load_distilbert():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(HF_REPO)
    mdl = AutoModelForSequenceClassification.from_pretrained(HF_REPO)
    mdl.eval()
    return tok, mdl


@st.cache_resource(show_spinner="Loading Classical ML model...")
def load_ml_model(path_str: str):
    return joblib.load(path_str)


def predict_bert_batch(texts: list[str]) -> tuple[list[str], np.ndarray]:
    import torch

    tok, mdl = load_distilbert()
    inputs = tok(
        texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    with torch.no_grad():
        logits = mdl(**inputs).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    id2label = mdl.config.id2label
    labels = [id2label.get(i, id2label.get(str(i), str(i))) for i in range(probs.shape[1])]
    return labels, probs


def predict_ml_batch(texts: list[str], path_str: str) -> tuple[list[str], np.ndarray]:
    mdl = load_ml_model(path_str)
    probs = mdl.predict_proba(texts)
    return list(mdl.classes_), probs


def word_importance(cleaned: str, top_idx: int, base_prob: float, predictor) -> pd.DataFrame | None:
    words = cleaned.split()
    if len(words) < 2:
        return None
    words_capped = words[:30]
    masked_texts = [
        " ".join(words_capped[:i] + words_capped[i + 1 :]) for i in range(len(words_capped))
    ]
    _, masked_probs = predictor(masked_texts)
    impacts = base_prob - masked_probs[:, top_idx]
    df_imp = pd.DataFrame({"Word": words_capped, "Impact": impacts})
    return df_imp.sort_values("Impact", ascending=False).head(8)


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
ml_model_file = find_file("best_ml_model.joblib")
model_options = ["DistilBERT (Fine-Tuned — Best)"]
if ml_model_file is not None:
    model_options.append("TF-IDF + Calibrated Linear SVM")

model_choice = st.sidebar.radio("Select Trained Model:", model_options)

st.sidebar.markdown("---")
st.sidebar.subheader("Test Set Benchmark")
st.sidebar.markdown(
    """
| Model | Acc | Macro F1 |
| :--- | :---: | :---: |
| Logistic Reg (Base) | 76.8% | 0.7125 |
| Calibrated SVM | 77.9% | 0.7191 |
| **DistilBERT** | **80.2%** | **0.7685** |
"""
)

# ---------------- Main UI ----------------
st.title("🧠 MoodLens: Can AI Understand Mental Health?")
st.info(
    "**Disclaimer:** This system is built strictly for academic and research purposes "
    "(CSE 466, Group 11, East Delta University). It is **not** a medical diagnostic tool."
)

sample_texts = {
    "Custom Input": "",
    "Sample 1 (Anxiety)": "I have been feeling so restless and nervous all night, my heart won't stop racing.",
    "Sample 2 (Normal)": "Had a wonderful lunch with my friends today and enjoyed watching a movie.",
    "Sample 3 (Stress)": "Work deadlines and exams are piling up and I feel completely overwhelmed.",
}
preset = st.selectbox("Try a sample or write your own:", list(sample_texts.keys()))

user_text = st.text_area(
    "Enter a sentence or short social media post:",
    value=sample_texts[preset],
    height=130,
    placeholder="Type or paste a sentence here...",
)

if st.button("Analyze Text", type="primary"):
    cleaned = clean_text(user_text)
    if not cleaned:
        st.warning("Please enter a valid sentence first.")
    else:
        use_bert = model_choice.startswith("DistilBERT")
        predictor = (
            predict_bert_batch
            if use_bert
            else (lambda txts: predict_ml_batch(txts, str(ml_model_file)))
        )

        labels, probs_batch = predictor([cleaned])
        probs = probs_batch[0]
        top_idx = int(np.argmax(probs))
        pred_label = labels[top_idx]
        confidence = float(probs[top_idx]) * 100

        st.success(
            f"**Predicted Category:** `{pred_label}`  —  **Confidence:** `{confidence:.1f}%`"
        )

        st.subheader("Confidence Across All 7 Categories")
        prob_df = (
            pd.DataFrame({"Category": labels, "Confidence (%)": np.round(probs * 100, 2)})
            .sort_values("Confidence (%)", ascending=False)
            .set_index("Category")
        )
        st.bar_chart(prob_df)

        st.subheader("Explanation 1: Most Influential Words in Your Input")
        imp_df = word_importance(cleaned, top_idx, float(probs[top_idx]), predictor)
        if imp_df is not None:
            st.caption(
                f"How much confidence in **{pred_label}** drops when each word is removed:"
            )
            st.bar_chart(imp_df.set_index("Word"))
        else:
            st.caption("Enter at least 2 words to see word-level importance.")

        st.subheader("Explanation 2: Test-Set Confusion Matrix")
        cm_name = "confusion_matrix_distilbert.png" if use_bert else "confusion_matrix_ml.png"
        cm_file = find_file(cm_name)
        if cm_file is not None:
            st.image(
                str(cm_file),
                caption=f"Unseen Test-Set Confusion Matrix ({model_choice})",
            )
        else:
            st.caption(f"Confusion matrix image (`{cm_name}`) not found in repository.")
