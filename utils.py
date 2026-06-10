import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_curve, auc
from sentence_transformers import SentenceTransformer
import shap

# ── Constants ────────────────────────────────────────────────────────────────

RISK_PHRASES = [
    'regulatory uncertainty', 'legacy debt burden', 'weak liquidity',
    'margin compression', 'high customer concentration', 'declining revenue',
    'short operating history', 'dependence on a few key accounts'
]

POSITIVE_PHRASES = [
    'recurring subscription', 'strong market position',
    'diversified customer base', 'strong cash generation',
    'long-term contracts', 'high barriers to entry'
]

FEATURE_COLS = [
    'revenue_m', 'ebitda_margin', 'debt_ratio', 'interest_coverage',
    'cash_ratio', 'years_in_operation', 'employee_count', 'revenue_growth',
    'sector_encoded', 'country_encoded', 'risk_signal_count', 'positive_signal_count'
]

# ── Data loading ─────────────────────────────────────────────────────────────

def load_data():
    """Load and merge all training data and scoring set."""
    companies = pd.read_csv('data/train_companies.csv')
    narratives = pd.read_csv('data/train_narratives.csv')
    outcomes   = pd.read_csv('data/train_outcomes.csv')
    scoring    = pd.read_csv('data/scoring_companies.csv')
    df = companies.merge(narratives, on='company_id').merge(outcomes, on='company_id')
    return df, scoring

# ── Feature engineering ──────────────────────────────────────────────────────

def add_signal_features(df):
    """Count explicit risk and positive signal phrases in narratives."""
    df = df.copy()
    df['risk_signal_count'] = df['business_description'].apply(
        lambda x: sum(p in x.lower() for p in RISK_PHRASES)
    )
    df['positive_signal_count'] = df['business_description'].apply(
        lambda x: sum(p in x.lower() for p in POSITIVE_PHRASES)
    )
    return df

def encode_categoricals(df, scoring):
    """Fit LabelEncoders on training data and apply to both datasets."""
    le_sector  = LabelEncoder()
    le_country = LabelEncoder()
    df = df.copy()
    scoring = scoring.copy()
    df['sector_encoded']       = le_sector.fit_transform(df['sector'])
    df['country_encoded']      = le_country.fit_transform(df['country'])
    scoring['sector_encoded']  = le_sector.transform(scoring['sector'])
    scoring['country_encoded'] = le_country.transform(scoring['country'])
    return df, scoring, le_sector, le_country

def build_features(df, scoring, n_pca=50, show_progress=True):
    """
    Generate sentence embeddings, reduce with PCA, and combine
    with structured features into final feature matrices.
    """
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    train_embeddings   = embed_model.encode(
        df['business_description'].tolist(), show_progress_bar=show_progress
    )
    scoring_embeddings = embed_model.encode(
        scoring['business_description'].tolist(), show_progress_bar=show_progress
    )

    pca = PCA(n_components=n_pca, random_state=42)
    train_emb_reduced   = pca.fit_transform(train_embeddings)
    scoring_emb_reduced = pca.transform(scoring_embeddings)

    X_train   = np.hstack([df[FEATURE_COLS].values,      train_emb_reduced])
    X_scoring = np.hstack([scoring[FEATURE_COLS].values, scoring_emb_reduced])
    y_train   = df['defaulted'].values

    feature_names = FEATURE_COLS + [f'embedding_{i}' for i in range(n_pca)]

    return X_train, X_scoring, y_train, feature_names, pca

# ── Model training ───────────────────────────────────────────────────────────

def train_model(X_train, y_train):
    """Train GradientBoosting with sample weights to handle class imbalance."""
    scale = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
    sample_weights = np.where(y_train == 1, scale, 1.0)

    model = GradientBoostingClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        max_features=0.8,
        random_state=42
    )
    model.fit(X_train, y_train, sample_weight=sample_weights)
    return model

def evaluate_model(model, X_train, y_train, n_splits=5):
    """Return cross-validation AUC scores using stratified k-fold."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    return cv_scores

def get_roc_curve(model, X_train, y_train):
    """Return fpr, tpr, and AUC for the ROC curve."""
    y_prob = model.predict_proba(X_train)[:, 1]
    fpr, tpr, _ = roc_curve(y_train, y_prob)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc

# ── Explainability ───────────────────────────────────────────────────────────

def get_shap_explainer(model):
    """Return a SHAP TreeExplainer for the trained model."""
    return shap.TreeExplainer(model)

def get_shap_values_for_company(explainer, X_scoring, idx):
    """Return SHAP values for a single company by index."""
    return explainer.shap_values(X_scoring[idx:idx + 1])[0]

# ── Scoring & risk labels ────────────────────────────────────────────────────

def get_risk_label(prob):
    """Convert default probability to human-readable risk label."""
    if prob > 0.5:
        return 'High'
    elif prob > 0.3:
        return 'Medium'
    return 'Low'

def score_companies(model, scoring, X_scoring):
    """Add predicted probability and risk label to scoring dataframe."""
    scoring = scoring.copy()
    scoring['predicted_default_probability'] = model.predict_proba(X_scoring)[:, 1]
    scoring['risk_rating'] = scoring['predicted_default_probability'].apply(get_risk_label)
    return scoring

# ── Full pipeline ────────────────────────────────────────────────────────────

def run_pipeline(show_progress=True):
    """
    End-to-end pipeline: load data → engineer features → train → score.
    Returns everything needed by the notebook and Streamlit app.
    """
    df, scoring = load_data()
    df      = add_signal_features(df)
    scoring = add_signal_features(scoring)
    df, scoring, le_sector, le_country = encode_categoricals(df, scoring)
    X_train, X_scoring, y_train, feature_names, pca = build_features(
        df, scoring, show_progress=show_progress
    )
    model     = train_model(X_train, y_train)
    explainer = get_shap_explainer(model)
    scoring   = score_companies(model, scoring, X_scoring)
    return {
        'df':           df,
        'scoring':      scoring,
        'X_train':      X_train,
        'X_scoring':    X_scoring,
        'y_train':      y_train,
        'feature_names': feature_names,
        'model':        model,
        'explainer':    explainer,
        'pca':          pca
    }