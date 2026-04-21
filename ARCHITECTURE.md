# Technical Architecture

Detailed overview of the system design, data pipeline, and model logic.

## System Flow
1. **Raw Data**: The system ingests `BankChurners.csv`.
2. **Preprocessing**: Data cleaning includes dropping non-predictive identifiers (CLIENTNUM), mode imputation for 'Unknown' categorical values, and feature encoding.
3. **Training**: We utilize **XGBoost** for its gradient boosting efficiency. To address the class imbalance, **SMOTE** is implemented during the training phase to synthetically generate minority class samples.
4. **Interface**: A Streamlit-based dashboard provides an interactive UI for single-point and batch inference, including automated financial value modeling.

## Logic Implementation (core/)
- preprocess.py: Manages the data pipeline, including MinMaxScaler for normalization and one-hot encoding for categorical variables.
- model.py: Implements the ChurnPredictor and ChurnModelTrainer classes. It handles model training, evaluation, and serialization (.pkl).
- biz_metrics.py: Contains logic for calculating Business ROI, churn risk levels (Low, Medium, High), and estimated cost savings from retention campaigns.
- monitoring.py: Integrates Evidently for data drift detection and quality monitoring.

## Success Metric & Rationale
We prioritize **Recall** as the success metric.
In customer churn prediction, the cost of a "False Negative" (failing to identify a customer who is about to churn) is significantly higher than the cost of a "False Positive" (targeting a healthy customer with retention efforts). High recall ensures maximum identification of at-risk customers, even at the expense of lower precision.

Refer to `notebooks/analysis.ipynb` for the experimentation data and performance comparisons between XGBoost, Random Forest, and Decision Trees.
