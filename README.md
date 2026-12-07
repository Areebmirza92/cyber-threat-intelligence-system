# NLP-Driven Cyber Threat Intelligence (CTI) Extraction & Prediction System

An end-to-end, production-ready Cyber Threat Intelligence (CTI) extraction, classification, analytics, and **STIX 2.1** reporting application built with **Python**, **scikit-learn**, **spaCy**, **Plotly**, and **Streamlit**, tailored to `Cybersecurity_Dataset (1).csv` (1,100 rows, 15 columns).

---

## Key Capabilities

1. **Multi-Feature NLP + Metadata Training Pipeline (`train_model.py`)**
   - Parses stringified Python list columns (`IOCs (Indicators of Compromise)`, `Keyword Extraction`, `Named Entities (NER)`) using `ast.literal_eval`.
   - Combines an IOC-preserving `TfidfVectorizer` (`token_pattern=r"(?u)\b[A-Za-z0-9_.\-/:]+\b"`, unigrams + bigrams) on `Cleaned Threat Description` + `Keyword Extraction` with `OneHotEncoder` (`Attack Vector`, `Threat Actor`, `Geographical Location`) and `StandardScaler` (`Severity Score`, `Sentiment in Forums`, `Word Count`).
   - Trains and compares **Logistic Regression**, **Random Forest**, and **Calibrated LinearSVC** via 80/20 stratified holdout and 5-fold stratified cross-validation for both **`Threat Category`** and **`Suggested Defense Mechanism`**.
   - Benchmarks trained classifiers against the dataset's baseline `Predicted Threat Category` column (~24.73% accuracy) and exports `cti_model.joblib` + `metrics.json`.

2. **Domain-Aware CTI NLP & IOC Extractor (`nlp_extractor.py`)**
   - Preserves special characters (`.`, `:`, `/`, `-`) using custom cybersecurity regex patterns to extract **IPv4 addresses**, **URLs**, **Domains**, **File Hashes (MD5/SHA-1/SHA-256)**, **Executables** (`.exe`, `.dll`, `.ps1`, etc.), and **CVE IDs**.
   - Runs **spaCy** (`en_core_web_sm` with automatic `spacy.blank("en")` fallback) + a custom cybersecurity **`EntityRuler`** tagging `THREAT_ACTOR`, `MALWARE_TYPE`, `TARGET_ASSET`, and `ATTACK_TECHNIQUE`.
   - Generates standardized **STIX 2.1 JSON** bundles (`identity`, `attack-pattern`, `threat-actor`, `malware`, `indicator`, `vulnerability`, `course-of-action`, and `relationship` objects).

3. **Interactive SOC Dashboard (`app.py`)**
   - **Tab 1 — Live Threat Analyzer & IOC Extractor:** Paste any raw threat description/log, configure vector/actor/severity metadata, inspect real-time ML predictions + domain-aware CTI signals, view highlighted IOCs/NER entities, review SOC remediation playbooks, and download STIX 2.1 JSON reports.
   - **Tab 2 — Dataset & Threat Intelligence Analytics:** Filterable Plotly visualizations of Threat Category distribution, Attack Vector vs. Severity heatmap, Threat Actor breakdown, Geographical distribution, and top parsed IOCs/NER entities.
   - **Tab 3 — Model Performance & Literature Benchmark:** Interactive comparison against the 24.73% baseline, per-class Classification Reports, Confusion Matrix heatmaps, Cramér's V feature-target diagnostics, and CTI NLP literature alignment.

---

## Repository Structure

```text
.
├── Cybersecurity_Dataset (1).csv   # 1,100-row, 15-column CTI dataset
├── train_model.py                  # EDA, preprocessing, model training & benchmarking
├── nlp_extractor.py                # Regex IOC extractor, spaCy EntityRuler & STIX 2.1 builder
├── app.py                          # Multi-tab Streamlit interactive CTI dashboard
├── cti_model.joblib                # Generated trained pipelines & LabelEncoders
├── metrics.json                    # Generated evaluation metrics, confusion matrices & EDA stats
├── requirements.txt                # Lightweight dependencies for local & cloud deployment
└── README.md                       # Documentation & deployment guide
```

---

## Local Setup & Execution

1. **Create and activate a virtual environment (recommended Python 3.10+):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   # Optional (enhances statistical ORG/GPE NER; EntityRuler works even without it):
   python -m spacy download en_core_web_sm
   ```

3. **Train models & generate evaluation metrics:**
   ```bash
   python train_model.py
   ```
   This produces `cti_model.joblib` and `metrics.json`.

4. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## Cloud Deployment

### Streamlit Community Cloud
1. Push this repository (including `Cybersecurity_Dataset (1).csv`, `cti_model.joblib`, `metrics.json`, `app.py`, `nlp_extractor.py`, `train_model.py`, and `requirements.txt`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy** — dependencies are lightweight enough to fit comfortably within Streamlit Community Cloud's free-tier memory limit.

### Hugging Face Spaces
1. Create a new Space with the **Streamlit** SDK.
2. Push all repository files to the Space repository.
3. Hugging Face Spaces will automatically install `requirements.txt` and serve `app.py`.
