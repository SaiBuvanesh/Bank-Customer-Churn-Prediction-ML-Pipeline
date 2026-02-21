"""
Data preprocessing pipeline for customer churn prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
import pickle
from pathlib import Path
from typing import Tuple, Optional
from loguru import logger


class ChurnDataPreprocessor:
    """Handles all data preprocessing steps for churn prediction."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = MinMaxScaler()
        self.feature_columns = None
        self.categorical_columns = None
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        logger.info(f"Loading data from {filepath}")
        df = pd.read_csv(filepath)
        cols_to_drop = ['CLIENTNUM', 
                        'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1',
                        'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2']
        df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        df_clean = df.copy()
        for col in df_clean.select_dtypes(include=['object']).columns:
            if 'Unknown' in df_clean[col].values:
                mode_val = df_clean[df_clean[col] != 'Unknown'][col].mode()
                if len(mode_val) > 0:
                    df_clean[col] = df_clean[col].replace('Unknown', mode_val[0])
        return df_clean
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        target_col = 'Attrition_Flag'
        if target_col in df.columns:
            y = df[target_col].map({'Existing Customer': 0, 'Attrited Customer': 1})
            X = df.drop(columns=[target_col])
        else:
            X, y = df.copy(), None
        
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        if fit: self.categorical_columns = categorical_cols
        
        X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=int)
        if fit: self.feature_columns = X_encoded.columns.tolist()
        
        return (X_encoded, y) if y is not None else X_encoded
    
    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        return self.scaler.fit_transform(X) if fit else self.scaler.transform(X)
    
    def apply_smote(self, X: np.ndarray, y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        smote = SMOTE(random_state=self.random_state)
        return smote.fit_resample(X, y)
    
    def preprocess_training_data(self, filepath: str, test_size: float = 0.2) -> Tuple:
        df = self.handle_missing_values(self.load_data(filepath))
        X, y = self.encode_categorical_features(df, fit=True)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=self.random_state, stratify=y)
        X_tr_sc = self.scale_features(X_tr, fit=True)
        X_te_sc = self.scale_features(X_te, fit=False)
        X_res, y_res = self.apply_smote(X_tr_sc, y_tr)
        return X_res, X_te_sc, y_res, y_te.values
    
    def preprocess_inference_data(self, df: pd.DataFrame) -> np.ndarray:
        df = self.handle_missing_values(df)
        X = self.encode_categorical_features(df, fit=False)
        if self.feature_columns:
            for col in self.feature_columns:
                if col not in X.columns: X[col] = 0
            X = X[self.feature_columns]
        return self.scale_features(X, fit=False)
    
    def save_preprocessor(self, filepath: str):
        state = {'scaler': self.scaler, 'feature_columns': self.feature_columns, 'categorical_columns': self.categorical_columns, 'random_state': self.random_state}
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f: pickle.dump(state, f)
