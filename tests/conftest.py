import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

@pytest.fixture
def sample_customer_data():
    """Returns a single customer record for testing."""
    return {
        'Customer_Age': 45,
        'Gender': 'M',
        'Dependent_count': 3,
        'Education_Level': 'Graduate',
        'Marital_Status': 'Married',
        'Income_Category': '$60K - $80K',
        'Card_Category': 'Blue',
        'Months_on_book': 39,
        'Total_Relationship_Count': 5,
        'Months_Inactive_12_mon': 1,
        'Contacts_Count_12_mon': 3,
        'Credit_Limit': 12691.0,
        'Total_Revolving_Bal': 777,
        'Avg_Open_To_Buy': 11914.0,
        'Total_Amt_Chng_Q4_Q1': 1.335,
        'Total_Trans_Amt': 1144,
        'Total_Trans_Ct': 42,
        'Total_Ct_Chng_Q4_Q1': 1.625,
        'Avg_Utilization_Ratio': 0.061
    }

@pytest.fixture
def sample_df(sample_customer_data):
    """Returns a DataFrame with multiple customer records."""
    data = [sample_customer_data.copy() for _ in range(5)]
    data[1]['Gender'] = 'F'
    data[2]['Education_Level'] = 'High School'
    return pd.DataFrame(data)
