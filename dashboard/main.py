import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import sys
from pathlib import Path

# Add project root to path
dashboard_dir = Path(__file__).parent
project_root = dashboard_dir.parent
sys.path.append(str(project_root))

from core.model import ChurnPredictor

# Page Configuration
st.set_page_config(
    page_title="Customer Retention Intelligence",
    layout="wide"
)

# Professional CSS
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        background-color: #002B5B;
        color: white;
        height: 45px;
        border-radius: 5px;
        font-weight: 500;
        margin-top: 20px;
    }
    .stButton>button:hover {
        background-color: #001C3D;
        border-color: #001C3D;
        color: white;
    }
    .main-title {
        font-size: 36px !important;
        font-weight: 700;
        color: #002B5B;
        margin-bottom: 5px;
    }
    .sub-title {
        font-size: 16px !important;
        color: #666666;
        margin-bottom: 30px;
    }
    .insight-card {
        padding: 15px;
        border-radius: 8px;
        background-color: #E8F0FE;
        border-left: 4px solid #1A73E8;
        margin-top: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Predictor
@st.cache_resource
def load_resources():
    try:
        predictor = ChurnPredictor(
            model_path=str(project_root / "models/churn_model.pkl"),
            preprocessor_path=str(project_root / "models/preprocessor.pkl")
        )
        return predictor
    except Exception as e:
        return None

predictor = load_resources()

# Header Section
st.markdown('<p class="main-title">Retention Intelligence System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Predict customer attrition risk using demographic and transaction data.</p>', unsafe_allow_html=True)

if predictor is None or predictor.model is None:
    st.error("Model artifacts not found. Please ensure 'models/' directory contains trained .pkl files.")
    st.stop()

# --- SIDEBAR: SETTINGS & INFO ---
st.sidebar.header("Financial Settings")
avg_clv = st.sidebar.slider("Avg. Customer Value ($)", 100, 10000, 2500, help="Estimated revenue value per customer.")

st.sidebar.divider()
st.sidebar.header("System Status")
st.sidebar.info(f"Model: {predictor.model.__class__.__name__}")
st.sidebar.write("This system identifies high-risk customers based on behavioral patterns and demographic factors.")

# --- MAIN CONTENT: PREDICTOR ---
tab1, tab2 = st.tabs(["Single Customer Prediction", "Batch Data Processing"])

with tab1:
    st.subheader("Customer Profile")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("**Demographics**")
        age = st.slider("Age", 18, 90, 45)
        gender = st.radio("Gender", ["M", "F"], horizontal=True)
        dependents = st.number_input("Dependents", 0, 10, 2)
        education = st.selectbox("Education", ["Uneducated", "High School", "College", "Graduate", "Post-Graduate", "Doctorate"], index=3)
    
    with col2:
        st.write("**Account Info**")
        card_type = st.selectbox("Card Category", ["Blue", "Silver", "Gold", "Platinum"])
        months_on_book = st.slider("Relationship Months", 0, 120, 36)
        income = st.selectbox("Income Range", ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +"], index=2)
        marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"], index=1)

    with col3:
        st.write("**Banking Activity**")
        products_held = st.slider("Total Products", 1, 10, 3)
        inactive_months = st.slider("Inactive Months (L12M)", 0, 12, 1)
        contacts = st.slider("Bank Contacts (L12M)", 0, 10, 2)
        credit_limit = st.number_input("Credit Limit ($)", 500, 100000, 5000)
        revolving_bal = st.number_input("Revolving Balance ($)", 0, 5000, 1200)

    # Transaction Metrics
    trans_amt = st.number_input("Total Transaction Amount (Last 12M) ($)", 100, 50000, 4500)
    trans_count = st.number_input("Total Transaction Count (Last 12M)", 1, 200, 65)

    # Prep Payload
    customer_payload = {
        "Customer_Age": age, "Gender": gender, "Dependent_count": dependents,
        "Education_Level": education, "Marital_Status": marital, "Income_Category": income,
        "Card_Category": card_type, "Months_on_book": months_on_book,
        "Total_Relationship_Count": products_held, "Months_Inactive_12_mon": inactive_months,
        "Contacts_Count_12_mon": contacts, "Credit_Limit": credit_limit,
        "Total_Revolving_Bal": int(revolving_bal), "Avg_Open_To_Buy": credit_limit - revolving_bal,
        "Total_Amt_Chng_Q4_Q1": 0.7, "Total_Trans_Amt": int(trans_amt),
        "Total_Trans_Ct": int(trans_count), "Total_Ct_Chng_Q4_Q1": 0.7,
        "Avg_Utilization_Ratio": round(revolving_bal/credit_limit, 3) if credit_limit > 0 else 0
    }

    if st.button("Run Prediction"):
        result = predictor.predict_single(customer_payload, return_proba=True, return_feature_importance=True)
        prob = result['churn_probability']
        
        st.divider()
        res_col1, res_col2 = st.columns([1, 1])
        
        with res_col1:
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob * 100,
                title = {'text': "Attrition Risk Score (%)"},
                gauge = {
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#002B5B"},
                    'steps': [
                        {'range': [0, 30], 'color': "#DAF7A6"},
                        {'range': [30, 70], 'color': "#FFC300"},
                        {'range': [70, 100], 'color': "#FF5733"}
                    ]
                }
            ))
            st.plotly_chart(fig, use_container_width=True)

        with res_col2:
            st.subheader("Results")
            if prob < 0.3:
                st.success(f"Risk Level: {result['churn_risk']} (Low)")
            elif prob < 0.7:
                st.warning(f"Risk Level: {result['churn_risk']} (Medium)")
                st.markdown(f'<div class="insight-card"><b>Financial Insight:</b> Potential revenue at risk is <b>${avg_clv:,.0f}</b>. Outreach recommended.</div>', unsafe_allow_html=True)
            else:
                st.error(f"Risk Level: {result['churn_risk']} (High)")
                st.markdown(f'<div class="insight-card"><b>Financial Insight:</b> High probability of losing <b>${avg_clv:,.0f}</b>. Priority intervention required.</div>', unsafe_allow_html=True)
            
            st.info("**Recommendation:** " + 
                    ("Standard retention." if prob < 0.3 else 
                     "Proactive outreach." if prob < 0.7 else 
                     "Immediate intervention."))

with tab2:
    st.subheader("Bulk File Processing")
    uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])
    
    if uploaded_file:
        data = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(data)}** records.")
        
        if st.button("Run Batch Prediction"):
            results = predictor.predict_batch(data, return_proba=True)
            
            high_risk = results[results['churn_risk'] == 'High']
            total_value = len(high_risk) * avg_clv
            
            st.write("### Preview of Results")
            st.dataframe(results[['churn_label', 'churn_probability', 'churn_risk']].head(10))
            
            m_col1, m_col2 = st.columns(2)
            m_col1.metric("Total High Risk Customers", len(high_risk))
            m_col2.metric("Total Revenue at Risk", f"${total_value:,.0f}")
            
            csv = results.to_csv(index=False).encode('utf-8')
            st.download_button("Download Full Report", data=csv, file_name="retention_results.csv", mime="text/csv")
