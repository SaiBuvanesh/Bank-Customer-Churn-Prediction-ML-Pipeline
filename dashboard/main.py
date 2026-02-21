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
    page_title="Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        height: 50px;
        font-size: 20px;
        border-radius: 10px;
        font-weight: bold;
    }
    .main-title {
        text-align: center;
        font-size: 50px !important;
        font-weight: 800;
        color: #FFFFFF;
        margin-bottom: 0px;
    }
    .sub-title {
        text-align: center;
        font-size: 20px !important;
        color: #B0B0B0;
        margin-bottom: 40px;
    }
    .result-card {
        padding: 30px;
        border-radius: 15px;
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        text-align: center;
        margin-top: 10px;
    }
    .factor-header {
        margin-top: 30px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Predictor (Load once)
@st.cache_resource
def load_predictor():
    try:
        return ChurnPredictor(
            model_path=str(project_root / "models/churn_model.pkl"),
            preprocessor_path=str(project_root / "models/preprocessor.pkl")
        )
    except Exception as e:
        return None

predictor = load_predictor()

st.markdown('<p class="main-title">Customer Churn Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Enter customer details to check if they are at risk of leaving.</p>', unsafe_allow_html=True)

if predictor is None or predictor.model is None:
    st.error("⚠️ Model not found! Please check the models/ directory.")
    st.stop()

# Display Model Info
model_name = predictor.model.__class__.__name__
st.sidebar.info(f"🤖 **Model in Use:**\n{model_name}")

# --- SIDEBAR INPUTS ---
st.sidebar.header("Customer Details")

# Demographic
st.sidebar.subheader("Demographics")
age = st.sidebar.slider("Age", 18, 90, 45)
gender = st.sidebar.radio("Gender", ["M", "F"], horizontal=True)
dependents = st.sidebar.slider("Dependents", 0, 5, 2)
education = st.sidebar.selectbox("Education", [
    "Uneducated", "High School", "College", "Graduate", "Post-Graduate", "Doctorate"
], index=3)
marital = st.sidebar.selectbox("Marital Status", ["Single", "Married", "Divorced"], index=1)
income = st.sidebar.selectbox("Income", [
    "Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +"
], index=2)

# Banking Behavior
st.sidebar.subheader("Account Details")
card_type = st.sidebar.selectbox("Card Tier", ["Blue", "Silver", "Gold", "Platinum"], index=0)
months_on_book = st.sidebar.slider("Months as Customer", 0, 60, 36)
credit_limit = st.sidebar.number_input("Credit Limit ($)", 1000, 50000, 8500)
total_revolving_bal = st.sidebar.number_input("Total Revolving Balance ($)", 0, 3000, 1000)

st.sidebar.subheader("Activity (Last 12 Mon)")
products_held = st.sidebar.slider("Products Held", 1, 6, 3)
inactive_months = st.sidebar.slider("Inactive Months", 0, 12, 2)
contacts_count = st.sidebar.slider("Contacts with Bank", 0, 6, 2)

st.sidebar.subheader("Transaction Data")
total_trans_amt = st.sidebar.number_input("Total Trans Amount ($)", 0, 20000, 4000)
total_trans_count = st.sidebar.number_input("Total Trans Count", 0, 150, 60)

# Derived features
avg_utilization = total_revolving_bal / credit_limit if credit_limit > 0 else 0
avg_open_to_buy = credit_limit - total_revolving_bal

# Prepare payload
customer_data = {
    "Customer_Age": age,
    "Gender": gender,
    "Dependent_count": dependents,
    "Education_Level": education,
    "Marital_Status": marital,
    "Income_Category": income,
    "Card_Category": card_type,
    "Months_on_book": months_on_book,
    "Total_Relationship_Count": products_held,
    "Months_Inactive_12_mon": inactive_months,
    "Contacts_Count_12_mon": contacts_count,
    "Credit_Limit": credit_limit,
    "Total_Revolving_Bal": int(total_revolving_bal),
    "Avg_Open_To_Buy": avg_open_to_buy,
    "Total_Amt_Chng_Q4_Q1": 0.7, 
    "Total_Trans_Amt": int(total_trans_amt),
    "Total_Trans_Ct": int(total_trans_count),
    "Total_Ct_Chng_Q4_Q1": 0.7, 
    "Avg_Utilization_Ratio": round(avg_utilization, 3)
}

# --- TABS ---
tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction (CSV)"])

with tab1:
    if st.button("Predict Churn Risk", key="single_predict"):
        with st.spinner("Analyzing risk profile..."):
            try:
                result = predictor.predict_single(customer_data, return_proba=True, return_feature_importance=True)
                prob = result['churn_probability']
                risk_label = result['churn_risk']
                
                st.markdown("---")
                col1, col2 = st.columns([1, 1], gap="large")
                
                with col1:
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = prob * 100,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Churn Probability %"},
                        gauge = {
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "darkblue"},
                            'steps' : [
                                {'range': [0, 30], 'color': "lightgreen"},
                                {'range': [30, 70], 'color': "yellow"},
                                {'range': [70, 100], 'color': "salmon"}],
                            'threshold' : {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 70}
                        }
                    ))
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.markdown("### Result Analysis")
                    if prob < 0.3: st.success(f"**{risk_label} Risk**\n\nCustomer is likely to STAY.")
                    elif prob < 0.7: st.warning(f"**{risk_label} Risk**\n\nCustomer is showing signs of leaving.")
                    else: st.error(f"**{risk_label} Risk**\n\nCustomer is VERY LIKELY to churn!")

                    st.info("💡 **Recommendation:** " + 
                            ("Send appreciation email." if prob < 0.3 else 
                             "Offer loyalty bonus." if prob < 0.7 else 
                             "IMMEDIATE intervention required! Offer retention package."))
                    
                st.markdown("### 🔍 Key Factors")
                if "top_features" in result and result["top_features"]:
                    feats = [f['feature'] for f in result['top_features'][:3]]
                    importances = [f['importance'] for f in result['top_features'][:3]]
                    chart_data = pd.DataFrame({'Factor': feats, 'Impact': importances})
                    st.bar_chart(chart_data.set_index('Factor'))
                    
            except Exception as e:
                st.error(f"Prediction Failed: {e}")

with tab2:
    st.header("📂 Bulk Processing")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Loaded **{len(batch_df)}** records.")
            if st.button("Predict All"):
                results_df = predictor.predict_batch(batch_df, return_proba=True)
                st.success("Analysis Complete!")
                st.dataframe(results_df[['churn_label', 'churn_probability', 'churn_risk']].head(10))
                st.metric("🚨 High Risk Customers", len(results_df[results_df['churn_risk'] == 'High']))
                csv = results_df.to_csv(index=False).encode('utf-8')
                st.download_button(label="Download Results CSV", data=csv, file_name="churn_predictions.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Error processing file: {e}")
