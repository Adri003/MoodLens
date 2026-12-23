# 🧠 MoodLens: Can AI Understand Mental Health?

**Course:** Python-Based Project Development (CSE 466)  
**Institution:** East Delta University  
**Instructor:** Arshiana Shamir, Lecturer, Dept. of CSE  
**Group:** 11 | **Section:** 01

> **Disclaimer:** This system is developed strictly for academic and research purposes. It is **not** a clinical or medical diagnostic tool.

---

## 1. Project Overview
**MoodLens** is an end-to-end NLP classification system that predicts mental health categories from short social media statements across **7 classes**:
`Anxiety`, `Bipolar`, `Depression`, `Normal`, `Personality disorder`, `Stress`, and `Suicidal`.

The web interface is built with **Streamlit** (`app.py`) and loads our saved models directly (no retraining on startup), returning:
- Predicted mental health category with **confidence score (%)**
- Probability distribution across all 7 categories
- **Explanation 1:** Word-level importance chart showing which words in the input drove the prediction
- **Explanation 2:** Unseen test-set Confusion Matrix

---

## 2. Dataset & Leakage-Free Data Pipeline
- **Dataset:** *Sentiment Analysis for Mental Health* (Kaggle, `Data/Combined Data.csv`)
- **Pipeline Script:** `python data_pipeline.py` (fixed seed `SEED = 42`)
  1. Drops unnamed index column, removes missing (`NaN`) rows, and enforces string types.
  2. Normalizes casing, strips URLs, and cleans whitespace.
  3. **Removes duplicate texts prior to splitting** to guarantee zero train–test leakage.
  4. Handles class imbalance via `class_weight='balanced'` (Classical ML) and inverse-frequency weighted `CrossEntropyLoss` (DistilBERT).
  5. Performs a **stratified 70% Train / 15% Validation / 15% Test split** (`Test = 7,656` unseen samples). Model selection was performed strictly using Validation **Macro F1**.

---

## 3. Model Comparison Results (`SEED = 42`)

| Model | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression *(Baseline)* | 0.7612 | 0.7127 | 0.7675 | 0.7125 |
| TF-IDF (1–2 n-grams) + Calibrated Linear SVM | 0.7751 | 0.7171 | 0.7787 | 0.7191 |
| **Fine-Tuned DistilBERT *(Weighted Loss)*** | **0.8002** | **0.7633** | **0.8020** | **0.7685** |

- **Saved Fine-Tuned DistilBERT Weights:** [`sobnom001/moodlens-distilbert`](https://huggingface.co/sobnom001/moodlens-distilbert) (auto-downloaded and cached by `app.py`)
- **Saved Classical ML Pipeline:** `best_ml_model.joblib`

---

## 4. Quick Start & Single Command Launch (Under 5 Minutes)

### Prerequisites
- Python 3.10+

### Installation
```bash
git clone https://github.com/Adri003/MoodLens.git
cd MoodLens
pip install -r requirements.txt
```

### Launch the Web Application (Single Command)
```bash
streamlit run app.py
```

*(Optional) Reproduce cleaned data splits from raw CSV:*
```bash
python data_pipeline.py
```

---

## 5. Team Members & Contributions
- **Adri Biswas** (`233000512`) — Repository setup, Exploratory Data Analysis (EDA), missing-value & duplicate cleaning, class distribution analysis, and stratified Train/Validation/Test data pipeline (`data_pipeline.py`, `EDA_and_train_test_split.ipynb`).
- **Hanan** (`233006412`) — Baseline `TF-IDF + Logistic Regression` and `TF-IDF + Calibrated Linear SVM` modeling, class-imbalance weighting, validation/test evaluation, confusion matrix generation, and documentation (`baseline_and_ml.ipynb`, `best_ml_model.joblib`, `README.md`).
- **Tasmim Sobnom Niha** (`233029512`) — Fine-tuning `distilbert-base-uncased` with class-weighted cross-entropy loss on GPU, Hugging Face model hosting, and building the interactive Streamlit UI with word-importance & confusion-matrix explanations (`03_distilbert_colab.ipynb`, `app.py`, `requirements.txt`).

---

## 6. References & Citations
1. Kaggle Dataset: *Sentiment Analysis for Mental Health* (`suchintikasarkar/sentiment-analysis-for-mental-health`).
2. V. Sanh et al., *"DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter,"* NeurIPS EMC² Workshop, 2019 (`distilbert-base-uncased` via Hugging Face `transformers`).
3. E. Turcan and K. McKeown, *"Dreaddit: A Reddit dataset for stress analysis in social media,"* LOUHI, 2019.
4. F. Pedregosa et al., *"Scikit-learn: Machine Learning in Python,"* JMLR, 2011.
