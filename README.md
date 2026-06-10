# fasa-credit-assessment
Fasanara Credit Risk Prediction Challenge

## Set up
1. Fork this repository to your own GitHub account.
2. Clone your forked repository to your local machine.
3. Create a new branch for your work.
4. Install any necessary dependencies

### Dependencies
- Python 3.12 or higher
- Set up

```bash
pip install uv
uv sync
```
- The above commnand will install the required dependencies listed in `pyproject.toml` to a virtual environment.


# AI Credit Risk Analyst — Fasanara Assessment

## Overview
A prototype AI-assisted credit risk screening tool that combines structured
financial data with unstructured company narratives to predict default
probability and generate analyst-style explanations for SME borrowers.

## Solution Architecture

```
data/ → utils.py (pipeline) → solution.ipynb (analysis)
                             → app.py (Streamlit interface)
                             → outputs/predictions.csv (deliverable)
```

## Approach

### 1. Data
- 1000 labelled training companies with financial features + narrative descriptions
- 50 unseen scoring companies to predict and explain
- 17.4% default rate — handled via sample weights

### 2. Feature Engineering
- **Structured features**: 8 financial ratios + sector + country (label encoded)
- **Text features**: MiniLM sentence embeddings (384-dim) reduced to 50 components via PCA
- **Signal features**: explicit risk/positive phrase counts from narratives
- Final feature matrix: 1000 × 62

### 3. Model
- **Algorithm**: Gradient Boosting Classifier
- **Class imbalance**: sample weights (scale = 4.75x for defaulters)
- **Evaluation**: Stratified 5-fold cross-validation
- **CV AUC**: 0.726 | **Default Recall**: 1.00

### 4. Explainability
- SHAP TreeExplainer for global and per-company feature importance
- Top drivers: `debt_ratio`, `interest_coverage`, `ebitda_margin`
- Aligns with traditional credit analysis theory

### 5. AI Explanations
- Claude API (`claude-sonnet-4-5`) generates 2-sentence analyst notes
- Prompt includes financial metrics, narrative, SHAP drivers, and market context
- Risk thresholds calibrated to market average default rate (17.4%):
  - 🟢 Low: < 15% → APPROVE
  - 🟡 Medium: 15–40% → MONITOR
  - 🔴 High: > 40% → AVOID

### 6. Interface
- Streamlit app (`app.py`) with company selector, SHAP chart, and live AI notes
- Full risk rankings table with portfolio overview

## Setup

```bash
pip install uv
uv sync
```

Create a `.env` file:
```
ANTHROPIC_API_KEY=your-key-here
```

Run the notebook:
```
Open solution.ipynb in VS Code and run all cells
```

Run the Streamlit app:
```bash
.venv\Scripts\python.exe -m streamlit run app.py
```

## Project Structure

```
fasa-credit-assessment/
├── data/
│   ├── train_companies.csv       # Structured financial features
│   ├── train_narratives.csv      # Business descriptions
│   ├── train_outcomes.csv        # Default labels
│   └── scoring_companies.csv     # Unseen companies to score
├── outputs/
│   ├── predictions.csv           # Required deliverable
│   ├── roc_curve.png             # Model performance
│   ├── shap_summary.png          # Feature importance
│   └── feature_distributions.png # EDA plots
├── solution.ipynb                # Main analysis notebook
├── app.py                        # Streamlit interface
├── utils.py                      # Shared pipeline functions
├── .env                          # API key (not committed)
└── README.md
```

## Outputs
- `outputs/predictions.csv` — default probabilities, risk ratings, explanations
- `outputs/roc_curve.png` — model performance curve
- `outputs/shap_summary.png` — global feature importance
- `outputs/feature_distributions.png` — EDA visualisations

## AI Tools Used
- **Claude Code for VS Code** — development assistance throughout
- **Claude API** — analyst explanation generation per company
- All design decisions are the author's own and fully explainable

## Limitations & Next Steps
- FinBERT embeddings would improve financial text understanding
- More training data would reduce CV score variance across folds
- Agentic architecture could enable deeper per-company analysis
- Nested cross-validation would give a more unbiased performance estimate
- Production system would require model monitoring and periodic retraining
