
"""
Script to evaluate a trained model.
Usage: python scripts/evaluate_model.py --data_path data/test_data.csv
"""

import argparse
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from loguru import logger
import json

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from core.model import ChurnPredictor
from core.biz_metrics import BusinessMetricsCalculator
from core.biz_metrics import setup_logging

def evaluate(data_path: str, model_path: str, preprocessor_path: str, output_path: str):
    """
    Evaluate the model.
    """
    setup_logging(app_name="evaluate_job")
    logger.info("Starting evaluation...")
    
    # Load model
    predictor = ChurnPredictor(
        model_path=model_path,
        preprocessor_path=preprocessor_path
    )
    
    # Load data
    try:
        df = pd.read_csv(data_path)
        logger.info(f"Loaded {len(df)} samples")
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        sys.exit(1)
        
    # Predict
    try:
        predictions_df = predictor.predict_batch(df, return_proba=True)
        
        # Assume 'Attrition_Flag' is the target column if present
        # Or 'churn_label' if it's already processed/ground truth available
        if 'Attrition_Flag' in df.columns:
            # Map to 0/1
            y_true = df['Attrition_Flag'].apply(lambda x: 1 if x == 'Attrited Customer' else 0).values
            y_pred = predictions_df['prediction'].values
            
            # Confusion matrix
            from sklearn.metrics import confusion_matrix, classification_report
            cm = confusion_matrix(y_true, y_pred)
            report = classification_report(y_true, y_pred, output_dict=True)
            
            logger.info("Classification Report generated")
            
            # Business Metrics
            calculator = BusinessMetricsCalculator()
            business_report = calculator.generate_business_report(
                confusion_matrix=cm,
                total_customers=len(df),
                model_metrics={'accuracy': report['accuracy']} # Simplified
            )
            
            # Save results
            results = {
                "classification_report": report,
                "business_report": business_report
            }
            
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=4)
                
            logger.info(f"Evaluation results saved to {output_path}")
            
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate churn prediction model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to test data")
    parser.add_argument("--model_path", type=str, default="models/churn_model.pkl", help="Path to model file")
    parser.add_argument("--preprocessor_path", type=str, default="models/preprocessor.pkl", help="Path to preprocessor file")
    parser.add_argument("--output", type=str, default="evaluation_report.json", help="Path to save report")
    
    args = parser.parse_args()
    
    evaluate(args.data_path, args.model_path, args.preprocessor_path, args.output)
