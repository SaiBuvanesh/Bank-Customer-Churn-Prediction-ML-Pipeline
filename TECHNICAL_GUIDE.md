# Developer Guide

A guide for developers and contributors to understand the codebase structure and development workflow.

## Getting Started
To understand the core logic, begin with `core/preprocess.py`. This module handles the initial data pipeline, ensuring the raw dataset is cleaned and encoded for model compatibility.

## Key Modules
- **`core/model.py`**: Contains the `ChurnPredictor` class used by the dashboard for inference and the `ChurnModelTrainer` for retraining.
- **`dashboard/main.py`**: Implements the Streamlit interface. It serves as the primary entry point for user interaction.
- **`data/BankChurners.csv`**: The primary dataset used for training and validation.

## Testing and Quality Assurance
Execute `pytest` from the root directory to run the unit test suite. Maintaining high test coverage is essential for ensuring pipeline reliability during feature additions.

## Common Development Tasks
1. **Feature Engineering**: Modify the preprocessing logic in `core/preprocess.py` to include new features or data transformations.
2. **Model Optimization**: Adjust the `XGBClassifier` hyperparameters or implement alternative algorithms in `core/model.py`.
3. **Draft Exploration**: Refer to `notebooks/analysis.ipynb` for the history of model performance trials and baseline comparisons.
