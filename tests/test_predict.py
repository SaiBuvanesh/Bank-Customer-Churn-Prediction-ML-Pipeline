
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from core.model import ChurnPredictor

class TestPrediction:
    
    @pytest.fixture
    def mock_predictor(self):
        """Create a predictor with mocked model and preprocessor."""
        predictor = ChurnPredictor()
        
        # Mock model
        predictor.model = MagicMock()
        predictor.model.predict.return_value = np.array([0])
        predictor.model.predict_proba.return_value = np.array([[0.8, 0.2]]) # 0.2 churn prob
        
        # Mock preprocessor
        predictor.preprocessor_state = {
            'scaler': MagicMock(),
            'feature_columns': [f"f{i}" for i in range(20)],
            'categorical_columns': []
        }
        predictor.feature_names = [f"f{i}" for i in range(20)]
        
        return predictor

    def test_predict_single(self, mock_predictor, sample_customer_data):
        """Test single prediction."""
        result = mock_predictor.predict_single(sample_customer_data)
        
        assert "prediction" in result
        assert "churn_probability" in result
        assert result["prediction"] == 0
        assert result["churn_probability"] == 0.2
        
    def test_predict_batch(self, mock_predictor, sample_df):
        """Test batch prediction."""
        # Update mocks for batch
        mock_predictor.model.predict.return_value = np.array([0] * len(sample_df))
        mock_predictor.model.predict_proba.return_value = np.array([[0.8, 0.2]] * len(sample_df))
        
        results = mock_predictor.predict_batch(sample_df)
        
        assert isinstance(results, pd.DataFrame)
        assert len(results) == len(sample_df)
        assert "churn_probability" in results.columns
        
    def test_risk_level(self, mock_predictor):
        """Test risk level categorization."""
        assert mock_predictor._get_risk_level(0.8) == "Very High"
        assert mock_predictor._get_risk_level(0.5) == "High"
        assert mock_predictor._get_risk_level(0.2) == "Low"
