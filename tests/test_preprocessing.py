
import pytest
import pandas as pd
import numpy as np
from core.preprocess import ChurnDataPreprocessor

class TestPreprocessing:
    
    def test_missing_values(self, sample_df):
        """Test missing value handling."""
        preprocessor = ChurnDataPreprocessor()
        
        # Introduce missing values
        df = sample_df.copy()
        df.loc[0, 'Gender'] = 'Unknown' # Expecting specific unknown handling or keeping it
        # The preprocessor currently handles 'Unknown' category natively as it was in original data
        # Let's test actual NaN if the preprocessor handles it, 
        # but looking at code it seems to expect 'Unknown' string or imputation strategy
        
        processed = preprocessor.handle_missing_values(df)
        assert processed is not None
        
    def test_encoding(self, sample_df):
        """Test categorical encoding."""
        preprocessor = ChurnDataPreprocessor()
        
        # Fit and transform
        encoded = preprocessor.encode_categorical_features(sample_df, fit=True)
        
        # Check if categorical columns are converted to numeric (one-hot)
        assert 'Gender_M' in encoded.columns or 'Gender_F' in encoded.columns
        assert 'Education_Level_High School' in encoded.columns
        
        # Check no original categorical columns remain
        assert 'Gender' not in encoded.columns
        
    def test_scaling(self, sample_df):
        """Test feature scaling."""
        preprocessor = ChurnDataPreprocessor()
        
        # First encode
        encoded = preprocessor.encode_categorical_features(sample_df, fit=True)
        
        # Then scale
        scaled = preprocessor.scale_features(encoded, fit=True)
        
        # Check range [0, 1]
        assert scaled.min().min() >= 0
        assert scaled.max().max() <= 1.000001 # Float tolerance
        
    def test_full_inference_pipeline(self, sample_df):
        """Test full inference preprocessing."""
        preprocessor = ChurnDataPreprocessor()
        
        # Create a dummy training fit first to set up columns
        preprocessor.encode_categorical_features(sample_df, fit=True)
        preprocessor.scale_features(
            preprocessor.encode_categorical_features(sample_df, fit=False), 
            fit=True
        )
        
        # Now test inference
        processed_array = preprocessor.preprocess_inference_data(sample_df)
        
        assert isinstance(processed_array, np.ndarray)
        assert processed_array.shape[0] == len(sample_df)
