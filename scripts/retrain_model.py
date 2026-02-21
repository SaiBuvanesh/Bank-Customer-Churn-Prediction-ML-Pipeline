
"""
Script to retrain the churn prediction model.
Usage: python scripts/retrain_model.py --data_path data/BankChurners.csv
"""

import argparse
from pathlib import Path
import sys
import pandas as pd
from loguru import logger

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from core.preprocess import ChurnDataPreprocessor
from core.model import ChurnModelTrainer
from core.biz_metrics import setup_logging

def retrain(data_path: str, model_dir: str = "models", register_model: bool = True):
    """
    Retrain the churn model.
    """
    setup_logging(app_name="retrain_job")
    logger.info(f"Starting model retraining using data from {data_path}")
    
    # 1. Preprocess data
    logger.info("Preprocessing data...")
    preprocessor = ChurnDataPreprocessor()
    try:
        X_train, X_test, y_train, y_test = preprocessor.preprocess_training_data(
            filepath=data_path
        )
        logger.info(f"Data split: Train={X_train.shape[0]}, Test={X_test.shape[0]}")
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        sys.exit(1)
        
    # 2. Train model
    logger.info("Training model...")
    trainer = ChurnModelTrainer(experiment_name="churn_retraining")
    
    # Optional: Tune hyperparameters (simplified for script)
    # best_model, best_params = trainer.tune_hyperparameters(X_train, y_train)
    
    # Train final model
    try:
        feature_names = preprocessor.feature_columns
        model, metrics = trainer.train_final_model(
            X_train, y_train, X_test, y_test,
            feature_names=feature_names
        )
        
        logger.info(f"Training completed. Metrics: {metrics}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)
        
    # 3. Save artifacts
    output_dir = Path(model_dir)
    output_dir.mkdir(exist_ok=True)
    
    model_path = output_dir / "churn_model.pkl"
    preprocessor_path = output_dir / "preprocessor.pkl"
    
    trainer.save_model(str(model_path))
    preprocessor.save_preprocessor(str(preprocessor_path))
    
    logger.info(f"Artifacts saved to {output_dir}")
    
    if register_model:
        logger.info("Model registered in MLflow (if configured via train_final_model)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrain churn prediction model")
    parser.add_argument("--data_path", type=str, default="data/BankChurners.csv", help="Path to training data")
    parser.add_argument("--model_dir", type=str, default="models", help="Directory to save models")
    
    args = parser.parse_args()
    
    if not Path(args.data_path).exists():
        logger.error(f"Data file not found: {args.data_path}")
        sys.exit(1)
        
    retrain(args.data_path, args.model_dir)
