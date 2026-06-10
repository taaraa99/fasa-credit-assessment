import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer
import anthropic
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(page_title="Fasanara Credit Risk Analyst", layout="wide")
st.title("🏦 AI Credit Risk Analyst")
st.caption("Fasanara Capital — SME Credit Risk Screening Tool")


@st.cache_resource
def load_model_and_data():
    companies = pd.read_csv('data/train_companies.csv')
    narratives = pd.read_csv('data/train_narratives.csv')
    outcomes = pd.read_csv('data/train_outcomes.csv')
    scoring = pd.read_csv('data/scoring_companies.csv')
    df = companies.merge(narratives, on='company_id').merge(outcomes, on='company_id')

    le_sector = LabelEncoder()
    le_country = LabelEncoder()
    df['sector_encoded'] = le_sector.fit_transform(df['sector'])
    df['country_encoded'] = le_country.fit_transform(df['country'])
    scoring['sector_encoded'] = le_sector.transform(scoring['sector'])
    scoring['country_encoded'] = le_country.transform(scoring['country'])

    risk_phrases = ['regulatory uncertainty', 'legacy debt burden', 'weak liquidity',
                    'margin compression', 'high customer concentration', 'declining revenue',
                    'short operating history', 'dependence on a few key accounts']
    positive_phrases = ['recurring subscription', 'strong market position',
                        'diversified customer base', 'strong cash generation']

    for dataset in [df, scoring]:
        dataset['risk_signal_count'] = dataset['business_description'].apply(
            lambda x: sum(phrase in x.lower() for phrase in risk_phrases))
        dataset['positive_signal_count'] = dataset['business_description'].apply(
            lambda x: sum(phrase in x.lower() for phrase in positive_phrases))

    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    train_embeddings = embed_model.encode(df['business_description'].tolist())
    scoring_embeddings = embed_model.encode(scoring['business_description'].tolist())

    pca = PCA(n_components=50, random_state=42)
    train_emb_reduced = pca.fit_transform(train_embeddings)
    scoring_emb_reduced = pca.transform(scoring_embeddings)

    feature_cols = ['revenue_m', 'ebitda_margin', 'debt_ratio', 'interest_coverage',
                    'cash_ratio', 'years_in_operation', 'employee_count', 'revenue_growth',
                    'sector_encoded', 'country_encoded', 'risk_signal_count', 'positive_signal_count']

    X_train = np.hstack([df[feature_cols].values, train_emb_reduced])
    X_scoring = np.hstack([scoring[feature_cols].values, scoring_emb_reduced])
    y_train = df['defaulted'].values

    scale = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
    sample_weights = np.where(y_train == 1, scale, 1.0)

    model = GradientBoostingClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.05,
        subsample=0.8, max_features=0.8, random_state=42
    )
    model.fit(X_train, y_train, sample_weight=sample_weights)

    scoring['predicted_default_probability'] = model.predict_proba(X_scoring)[:, 1]
    scoring['risk_rating'] = scoring['predicted_default_probability'].apply(
        lambda x: 'High' if x > 0.5 else ('Medium' if x > 0.3 else 'Low'))

    explainer = shap.TreeExplainer(model)
    feature_names = feature_cols + [f'embedding_{i}' for i in range(50)]

    return model, scoring, X_scoring, explainer, feature_names, feature_cols


model, scoring, X_scoring, explainer, feature_names, feature_cols = load_model_and_data()

# Sidebar - company selector
st.sidebar.header("Select Company")
# company_options = scoring[['company_id', 'company_name']].apply(
#     lambda r: f"{r['company_id']} — {r['company_name']}", axis=1).tolist()
company_options = scoring[['company_id', 'company_name']].apply(
    lambda r: f"{r['company_id']} — {r['company_name'].split('#')[0].strip()}", axis=1).tolist()
selected = st.sidebar.selectbox("Company", company_options)
company_id = int(selected.split(" — ")[0])

row = scoring[scoring['company_id'] == company_id].iloc[0]
idx = scoring[scoring['company_id'] == company_id].index[0]
scoring_idx = scoring.index.get_loc(idx)

# Main layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader(f"📊 {row['company_name'].split('#')[0].strip()}")
    st.write(f"**Sector:** {row['sector']} | **Country:** {row['country']}")
    st.write(f"**Years in operation:** {row['years_in_operation']}")

    prob = row['predicted_default_probability']
    rating = row['risk_rating']
    color = "🔴" if rating == "High" else ("🟡" if rating == "Medium" else "🟢")

    st.metric("Default Probability", f"{prob:.1%}")
    st.write(f"**Risk Rating:** {color} {rating}")

    st.subheader("📈 Financial Metrics")
    metrics = {
        "Revenue ($M)": f"{row['revenue_m']:.1f}",
        "EBITDA Margin": f"{row['ebitda_margin']:.1%}",
        "Debt Ratio": f"{row['debt_ratio']:.2f}",
        "Interest Coverage": f"{row['interest_coverage']:.2f}x",
        "Cash Ratio": f"{row['cash_ratio']:.2f}",
        "Revenue Growth": f"{row['revenue_growth']:.1%}"
    }
    for k, v in metrics.items():
        st.write(f"**{k}:** {v}")

    st.subheader("📝 Business Description")
    st.write(row['business_description'])

with col2:
    st.subheader("🔍 SHAP Feature Importance")
    shap_vals = explainer.shap_values(X_scoring[scoring_idx:scoring_idx + 1])[0]
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:8]

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ['red' if shap_vals[i] > 0 else 'blue' for i in top_idx]
    ax.barh([feature_names[i] for i in top_idx[::-1]],
            [shap_vals[i] for i in top_idx[::-1]], color=colors[::-1])
    ax.set_xlabel('SHAP Value')
    ax.set_title('Top Risk Drivers')
    ax.axvline(x=0, color='black', linewidth=0.5)
    st.pyplot(fig)

    st.subheader("🤖 AI Analyst Note")
    if st.button("Generate Analyst Note"):
        with st.spinner("Generating..."):
            client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            prompt = (
                f"You are a credit risk analyst. Write a concise 2-sentence analyst note for:\n\n"
                f"Company: {row['company_name']} | Sector: {row['sector']} | Country: {row['country']}\n"
                f"EBITDA Margin: {row['ebitda_margin']:.1%} | Debt Ratio: {row['debt_ratio']:.2f} | "
                f"Interest Coverage: {row['interest_coverage']:.2f}x | Cash Ratio: {row['cash_ratio']:.2f} | "
                f"Revenue Growth: {row['revenue_growth']:.1%} | Default Probability: {prob:.1%}\n"
                f"Narrative: {row['business_description']}\n\n"
                f"2 sentences: key risk factors, then final verdict."
            )
            message = client.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=150,
                messages=[{"role": "user", "content": prompt}]
            )
            st.write(message.content[0].text)

# Bottom - full rankings table
st.subheader("📋 All Companies — Risk Rankings")
display_df = scoring[['company_id', 'company_name', 'sector', 'country',
                       'predicted_default_probability', 'risk_rating']].sort_values(
    'predicted_default_probability', ascending=False)
st.dataframe(display_df, use_container_width=True)
