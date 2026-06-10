
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import anthropic
from dotenv import load_dotenv
import os

from utils import run_pipeline, get_shap_values_for_company, generate_explanation, validate_environment

load_dotenv()

st.set_page_config(page_title="Fasanara Credit Risk Analyst", layout="wide")
st.title("🏦 AI Credit Risk Analyst")
st.caption("Fasanara Capital — SME Credit Risk Screening Tool")


@st.cache_resource
def load_pipeline():
    try:
        validate_environment()
    except EnvironmentError as e:
        st.error(str(e))
        st.stop()
    return run_pipeline(show_progress=False)


pipeline      = load_pipeline()
scoring       = pipeline['scoring']
X_scoring     = pipeline['X_scoring']
explainer     = pipeline['explainer']
feature_names = pipeline['feature_names']

# ── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.header("Select Company")
company_options = scoring[['company_id', 'company_name']].apply(
    lambda r: f"{r['company_id']} — {r['company_name'].split('#')[0].strip()}", axis=1
).tolist()
selected   = st.sidebar.selectbox("Company", company_options)
company_id = int(selected.split(" — ")[0])

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Portfolio Overview")
counts = scoring['risk_rating'].value_counts()
st.sidebar.metric("🔴 High Risk",   counts.get('High',   0))
st.sidebar.metric("🟡 Medium Risk", counts.get('Medium', 0))
st.sidebar.metric("🟢 Low Risk",    counts.get('Low',    0))

st.sidebar.markdown("---")
st.sidebar.caption(
    "Risk thresholds based on market average default rate of 17.4%:\n"
    "- 🟢 Low: < 15%\n"
    "- 🟡 Medium: 15% – 40%\n"
    "- 🔴 High: > 40%"
)

# ── Selected company data ─────────────────────────────────────────────────────

row        = scoring[scoring['company_id'] == company_id].iloc[0]
idx        = scoring.index.get_loc(scoring[scoring['company_id'] == company_id].index[0])
prob       = row['predicted_default_probability']
rating     = row['risk_rating']
color_icon = "🔴" if rating == "High" else ("🟡" if rating == "Medium" else "🟢")
clean_name = row['company_name'].split('#')[0].strip()

# ── Main layout ───────────────────────────────────────────────────────────────

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader(f"📊 {clean_name}")
    st.write(f"**Sector:** {row['sector']} | **Country:** {row['country']}")
    st.write(f"**Years in operation:** {row['years_in_operation']}")

    st.metric("Default Probability", f"{prob:.1%}")
    st.write(f"**Risk Rating:** {color_icon} {rating}")

    st.subheader("📈 Financial Metrics")
    metrics = {
        "Revenue ($M)":      f"{row['revenue_m']:.1f}",
        "EBITDA Margin":     f"{row['ebitda_margin']:.1%}",
        "Debt Ratio":        f"{row['debt_ratio']:.2f}",
        "Interest Coverage": f"{row['interest_coverage']:.2f}x",
        "Cash Ratio":        f"{row['cash_ratio']:.2f}",
        "Revenue Growth":    f"{row['revenue_growth']:.1%}",
    }
    for k, v in metrics.items():
        st.write(f"**{k}:** {v}")

    st.subheader("📝 Business Description")
    st.write(row['business_description'])

with col2:
    st.subheader("🔍 SHAP Feature Importance")
    shap_vals = get_shap_values_for_company(explainer, X_scoring, idx)
    top_idx   = np.argsort(np.abs(shap_vals))[::-1][:8]

    fig, ax = plt.subplots(figsize=(6, 4))
    colors  = ['red' if shap_vals[i] > 0 else 'steelblue' for i in top_idx]
    ax.barh(
        [feature_names[i] for i in top_idx[::-1]],
        [shap_vals[i]     for i in top_idx[::-1]],
        color=colors[::-1]
    )
    ax.set_xlabel('SHAP Value (impact on default probability)')
    ax.set_title('Top Risk Drivers')
    ax.axvline(x=0, color='black', linewidth=0.8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.subheader("🤖 AI Analyst Note")
    if st.button("Generate Analyst Note"):
        with st.spinner("Generating analyst note..."):
            try:
                client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
                st.info(generate_explanation(row, client))
            except Exception as e:
                st.error(f"Could not generate explanation: {str(e)}")

# ── Full rankings table ───────────────────────────────────────────────────────

st.markdown("---")
st.subheader("📋 All Companies — Risk Rankings")

display_df = (
    scoring[['company_id', 'company_name', 'sector', 'country',
              'predicted_default_probability', 'risk_rating']]
    .copy()
    .sort_values('predicted_default_probability', ascending=False)
)
display_df['company_name'] = display_df['company_name'].apply(
    lambda x: x.split('#')[0].strip()
)
display_df['predicted_default_probability'] = (
    display_df['predicted_default_probability'].map('{:.1%}'.format)
)

st.dataframe(display_df, use_container_width=True)