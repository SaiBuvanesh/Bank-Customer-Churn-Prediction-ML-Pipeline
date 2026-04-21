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
from core.biz_metrics import BusinessMetricsCalculator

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
    .metric-card {
        padding: 20px;
        border-radius: 10px;
        background-color: #F8F9FA;
        border-left: 5px solid #002B5B;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Predictor and ROI Calculator
@st.cache_resource
def load_resources():
    try:
        predictor = ChurnPredictor(
            model_path=str(project_root / "models/churn_model.pkl"),
            preprocessor_path=str(project_root / "models/preprocessor.pkl")
        )
        biz_calculator = BusinessMetricsCalculator()
        return predictor, biz_calculator
    except Exception as e:
        return None, None

predictor, biz_calculator = load_resources()

# Header Section
st.markdown('<p class="main-title">Retention Intelligence System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Advanced prediction and business analysis for customer attrition risk.</p>', unsafe_allow_html=True)

if predictor is None or predictor.model is None:
    st.error("Model artifacts not found. Please ensure 'models/' directory contains trained .pkl files.")
    st.stop()

# --- SIDEBAR: NAVIGATION & GLOBAL INFO ---
st.sidebar.header("System Navigation")
page = st.sidebar.radio("Go to", ["Predictor", "Business Impact"])

st.sidebar.divider()
st.sidebar.info(f"Model: {predictor.model.__class__.__name__}")

# --- PAGE: PREDICTOR ---
if page == "Predictor":
    tab1, tab2 = st.tabs(["Single Customer", "Batch Analysis"])
    
    with tab1:
        st.subheader("Customer Profile Details")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write("**Demographics**")
            age = st.slider("Age", 18, 90, 45)
            gender = st.radio("Gender", ["M", "F"], horizontal=True)
            dependents = st.number_input("Dependents", 0, 10, 2)
            education = st.selectbox("Education", ["Uneducated", "High School", "College", "Graduate", "Post-Graduate", "Doctorate"], index=3)
        
        with col2:
            st.write("**Account Information**")
            card_type = st.selectbox("Card Category", ["Blue", "Silver", "Gold", "Platinum"])
            months_on_book = st.slider("Relationship Months", 0, 120, 36)
            income = st.selectbox("Income Range", ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +"], index=2)
            marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"], index=1)

        with col3:
            st.write("**Activity & Transactions**")
            products_held = st.slider("Total Products", 1, 10, 3)
            inactive_months = st.slider("Inactive Months (L12M)", 0, 12, 1)
            contacts = st.slider("Bank Contacts (L12M)", 0, 10, 2)
            credit_limit = st.number_input("Credit Limit ($)", 500, 100000, 5000)
            revolving_bal = st.number_input("Revolving Balance ($)", 0, 5000, 1200)

        # Transaction Metrics (Simplified for UI, using averages/defaults for internal logic)
        trans_amt = st.number_input("Total Transaction Amount (L12M) ($)", 100, 50000, 4500)
        trans_count = st.number_input("Total Transaction Count (L12M)", 1, 200, 65)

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

        if st.button("Analyze Risk Profile"):
            result = predictor.predict_single(customer_payload, return_proba=True, return_feature_importance=True)
            prob = result['churn_probability']
            
            st.divider()
            res_col1, res_col2 = st.columns([1, 1])
            
            with res_col1:
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob * 100,
                    title = {'text': "Attrition Risk Score"},
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#002B5B"},
                        'steps': [
                            {'range': [0, 30], 'color': "#DAF7A6"},
                            {'range': [30, 70], 'color': "#FFC300"},
                            {'range': [70, 100], 'color': "#FF5733"}
                        ],
                        'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': 70}
                    }
                ))
                st.plotly_chart(fig, use_container_width=True)

            with res_col2:
                st.subheader("Risk Assessment")
                if prob < 0.3:
                    st.success(f"Risk Level: {result['churn_risk']} - Highly Stable")
                    st.write("Customer shows consistent behavior. Standard retention strategies recommended.")
                elif prob < 0.7:
                    st.warning(f"Risk Level: {result['churn_risk']} - At Risk")
                    st.write("Engagement patterns are changing. Consider proactive outreach or loyalty incentives.")
                else:
                    st.error(f"Risk Level: {result['churn_risk']} - Critical Danger")
                    st.write("High probability of attrition. Immediate intervention or specialized retention packages required.")
                
                st.info("**Recommendation:** " + 
                        ("Monitor account health." if prob < 0.3 else 
                         "Targeted discount offer." if prob < 0.7 else 
                         "Senior account manager intervention."))

    with tab2:
        st.subheader("Batch Data Processing")
        uploaded_file = st.file_uploader("Upload customer dataset (CSV)", type=["csv"])
        
        if uploaded_file:
            data = pd.read_csv(uploaded_file)
            st.write(f"Analyzed **{len(data)}** records successfully.")
            
            if st.button("Execute Batch Prediction"):
                results = predictor.predict_batch(data, return_proba=True)
                
                high_risk = results[results['churn_risk'] == 'High']
                st.write("### Prediction Summary")
                st.dataframe(results[['churn_label', 'churn_probability', 'churn_risk']].head(10))
                
                st.metric("Identified High Risk Customers", len(high_risk))
                
                csv = results.to_csv(index=False).encode('utf-8')
                st.download_button("Download Full Analysis", data=csv, file_name="retention_analysis.csv", mime="text/csv")

# --- PAGE: BUSINESS IMPACT ---
elif page == "Business Impact":
    st.subheader("Business ROI and Retention Simulation")
    st.write("Estimate the financial impact of the retention system based on historical performance or "
             "projected batch results.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.write("**Model Performance Input**")
        tp = st.number_input("True Positives (Identified Churners)", 0, 10000, 150)
        fp = st.number_input("False Positives (Wasted Efforts)", 0, 10000, 45)
        fn = st.number_input("False Negatives (Missed Churners)", 0, 10000, 20)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.write("**Financial Parameters**")
        avg_clv = st.number_input("Avg Customer Lifetime Value ($)", 100, 50000, 2500)
        ret_cost = st.number_input("Retention Campaign Cost/User ($)", 10, 5000, 150)
        success_rate = st.slider("Retention Success Rate", 0.0, 1.0, 0.6)
        st.markdown('</div>', unsafe_allow_html=True)

    if st.button("Calculate Economic Impact"):
        # Custom calculation for logic
        customers_saved = int(tp * success_rate)
        value_protected = customers_saved * avg_clv
        total_campaign_cost = (tp + fp) * ret_cost
        net_financial_gain = value_protected - total_campaign_cost
        
        st.divider()
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Customers Protected", customers_saved)
        m_col2.metric("Total Campaign Cost", f"${total_campaign_cost:,.2f}")
        m_col3.metric("Net Financial Benefit", f"${net_financial_gain:,.2f}", delta=f"{net_financial_gain:,.0f}")
        
        st.write("---")
        st.write("**Analysis Note:** This simulation assumes that identified high-risk customers "
                 "are targeted with a retention campaign. The 'Net Financial Benefit' accounts for "
                 "the cost of campaigns for both correctly identified churners and healthy customers "
                 "(False Positives).")
