"""
Modeling module for customer churn.
Handles model training, evaluation, tracking (MLflow), and inference.
"""

import numpy as np
import pandas as pd
import pickle
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from pathlib import Path
from typing import Dict, Tuple, Optional, Union, List
from loguru import logger
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# Internal imports
from core.preprocess import ChurnDataPreprocessor


class ChurnModelTrainer:
    """Handles model training, evaluation, and MLflow tracking."""
    
    def __init__(
        self,
        experiment_name: str = "customer_churn_prediction",
        random_state: int = 42
    ):
        self.experiment_name = experiment_name
        self.random_state = random_state
        self.model = None
        self.best_params = None
        
        # Set up MLflow
        try:
            mlflow.set_experiment(experiment_name)
        except Exception as e:
            logger.warning(f"Could not set MLflow experiment: {e}")
        
    def train_final_model(
        self,
        model_class,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        params: Optional[Dict] = None,
        feature_names: Optional[list] = None
    ) -> object:
        """Train final model with best parameters and log to MLflow."""
        logger.info("Training final model")
        
        if params is None:
            params = {
                'learning_rate': 0.3,
                'max_depth': 6,
                'n_estimators': 100,
                'random_state': self.random_state,
                'eval_metric': 'logloss'
            }
        
        with mlflow.start_run(run_name="final_model"):
            model = model_class(**params)
            model.fit(X_train, y_train)
            
            # Evaluate
            metrics = self._evaluate_model(model, X_test, y_test)
            
            # Feature importance
            if feature_names is not None and hasattr(model, 'feature_importances_'):
                feature_importance = self._get_feature_importance(model, feature_names)
                self._plot_feature_importance(feature_importance)
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            
            # Log model
            signature = infer_signature(X_train, model.predict(X_train))
            mlflow.sklearn.log_model(
                model,
                "model",
                signature=signature,
                registered_model_name="churn_prediction_model"
            )
            
            self.model = model
            
        return model
    
    def _evaluate_model(self, model, X_test, y_test) -> Dict[str, float]:
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        logger.info(f"Final model metrics: {metrics}")
        return metrics

    def _get_feature_importance(self, model, feature_names) -> pd.DataFrame:
        importance = model.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        return feature_importance

    def _plot_feature_importance(self, feature_importance, top_n=20):
        plt.figure(figsize=(10, 8))
        top_features = feature_importance.head(top_n)
        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title(f'Top {top_n} Feature Importance')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300)
        plt.close()

    def save_model(self, filepath: str):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)


class ChurnPredictor:
    """Handles churn predictions using trained model."""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        preprocessor_path: Optional[str] = None
    ):
        self.model = None
        self.preprocessor_state = None
        self.feature_names = None
        
        if model_path and preprocessor_path:
            self._load_from_files(model_path, preprocessor_path)
    
    def _load_from_files(self, model_path: str, preprocessor_path: str):
        logger.info(f"Loading model from {model_path}")
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        logger.info(f"Loading preprocessor from {preprocessor_path}")
        with open(preprocessor_path, 'rb') as f:
            self.preprocessor_state = pickle.load(f)
            self.feature_names = self.preprocessor_state.get('feature_columns', None)
    
    def predict_single(
        self,
        customer_data: Union[Dict, pd.DataFrame],
        return_proba: bool = True,
        return_feature_importance: bool = False
    ) -> Dict:
        if self.model is None:
            raise ValueError("Model not loaded.")
        
        df = pd.DataFrame([customer_data]) if isinstance(customer_data, dict) else customer_data.copy()
        
        # Preprocess
        preprocessor = ChurnDataPreprocessor()
        preprocessor.scaler = self.preprocessor_state['scaler']
        preprocessor.feature_columns = self.preprocessor_state['feature_columns']
        preprocessor.categorical_columns = self.preprocessor_state['categorical_columns']
        
        X = preprocessor.preprocess_inference_data(df)
        
        # Predict
        prediction = self.model.predict(X)[0]
        result = {
            'prediction': int(prediction),
            'churn_label': 'Attrited Customer' if prediction == 1 else 'Existing Customer',
            'churn_risk': 'High' if prediction == 1 else 'Low'
        }
        
        if return_proba:
            proba = self.model.predict_proba(X)[0]
            result['churn_probability'] = float(proba[1])
        
        if return_feature_importance and hasattr(self.model, 'feature_importances_'):
            feature_importance = self.model.feature_importances_
            if self.feature_names:
                top_features = sorted(zip(self.feature_names, feature_importance), key=lambda x: x[1], reverse=True)[:10]
                result['top_features'] = [{'feature': feat, 'importance': float(imp)} for feat, imp in top_features]
        
        return result
    
    def predict_batch(self, customers_data: pd.DataFrame, return_proba: bool = True) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Model not loaded.")
        
        preprocessor = ChurnDataPreprocessor()
        preprocessor.scaler = self.preprocessor_state['scaler']
        preprocessor.feature_columns = self.preprocessor_state['feature_columns']
        preprocessor.categorical_columns = self.preprocessor_state['categorical_columns']
        
        X = preprocessor.preprocess_inference_data(customers_data)
        predictions = self.model.predict(X)
        
        results = customers_data.copy()
        results['churn_label'] = ['Attrited Customer' if p == 1 else 'Existing Customer' for p in predictions]
        results['churn_risk'] = ['High' if p == 1 else 'Low' for p in predictions]
        
        if return_proba:
            results['churn_probability'] = self.model.predict_proba(X)[:, 1]
        
        return results
    def _get_risk_level(self, probability: float) -> str:
        if probability >= 0.7: return 'Very High'
        elif probability >= 0.5: return 'High'
        elif probability >= 0.3: return 'Medium'
        else: return 'Low'

    def get_high_risk_customers(self, customers_data: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
        predictions = self.predict_batch(customers_data, return_proba=True)
        return predictions[predictions['churn_probability'] >= threshold].sort_values('churn_probability', ascending=False)
