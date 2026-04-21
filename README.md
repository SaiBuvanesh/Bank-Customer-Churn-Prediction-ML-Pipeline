# Bank Customer Churn Prediction System

An end-to-end machine learning pipeline designed to predict customer attrition in the banking sector. This project leverages XGBoost for high-performance classification and SMOTE for addressing class imbalance.

## Overview
Customer churn is a significant business challenge. This system identifies high-risk customers based on demographic and transaction data insights, enabling proactive retention strategies. It includes a complete data processing pipeline, model training scripts, and an interactive Streamlit dashboard.

## Project Demo
- **Live Application:** [Streamlit Dashboard](https://bank-customer-churn-prediction-ml-pipeline.streamlit.app/)
- **Video Walkthrough:** [Chrun Project Demo.mp4](Chrun%20Project%20Demo.mp4)

## Technical Tech Stack
- **Language:** Python 3.8+
- **Machine Learning:** Scikit-Learn, XGBoost, Imbalanced-Learn
- **Visualization:** Streamlit, Plotly
- **Logging:** Loguru

## Project Structure
```
├── core/           # Data preprocessing, model logic, and business metrics
├── dashboard/      # Streamlit user interface
├── notebooks/      # Model trials and experimentation (analysis.ipynb)
├── data/           # Dataset storage (BankChurners.csv)
├── models/         # Serialized model and preprocessor artifacts
├── scripts/        # Automation for evaluation and retraining
└── tests/          # Unit tests for core pipeline reliability
```

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd <repository-name>
   ```

2. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Dashboard:**
   - **Windows:** Double-click `run_dashboard.bat`.
   - **CLI:** `streamlit run dashboard/main.py`

## Model Logic and Methodology

### Algorithm Selection
The system uses **XGBoost (Extreme Gradient Boosting)**, selected for its efficiency in handling structured data and its ability to capture complex non-linear relationships. 

### Class Imbalance Handling
The dataset exhibits a significant imbalance (majority existing customers vs. minority churners). To prevent model bias, we utilize **SMOTE (Synthetic Minority Over-sampling Technique)** during training to generate synthetic data points for the minority class, ensuring the model learns the characteristics of at-risk customers effectively.

### Success Metric: Recall
The success of the system is measured primarily by **Recall**. In a banking environment, the business cost of a missed churner (False Negative) is much higher than that of a False Positive. High recall ensures that the majority of potential churners are flagged for intervention.

Refer to `notebooks/analysis.ipynb` for detailed experimentation logs, featuring comparisons with Logistic Regression and Random Forest models.

[Sai Buvanesh](https://github.com/saibuvanesh)
