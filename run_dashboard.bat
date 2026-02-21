@echo off
:: This script activates the virtual environment and launches the dashboard.
:: Adjust 'venv_churn_ml' if you named your environment differently.

echo [1/2] Activating Virtual Environment...
if exist venv_churn_ml\Scripts\activate.bat (
    call venv_churn_ml\Scripts\activate.bat
) else (
    echo [ERROR] Virtual environment 'venv_churn_ml' not found.
    echo Please create it first: python -m venv venv_churn_ml
    echo Then install dependencies: pip install -r requirements.txt
    pause
    exit /b
)

echo [2/2] Starting Churn Predictor Dashboard...
streamlit run dashboard/main.py
pause
