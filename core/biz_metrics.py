"""
Utility functions for logging and business metrics.
"""

import sys
from pathlib import Path
from loguru import logger
import pandas as pd
import numpy as np
from typing import Dict, Optional

def setup_logging(
    log_level: str = "INFO",
    log_dir: str = "logs",
    app_name: str = "churn_app"
) -> None:
    """Configure logging with loguru."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    logger.remove()
    logger.add(sys.stderr, level=log_level, format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>")
    logger.add(str(log_path / f"{app_name}.log"), rotation="10 MB", retention="1 month", level=log_level)
    
    logger.info(f"Logging configured for {app_name}")


class BusinessMetricsCalculator:
    """Calculate business metrics for churn prediction."""
    
    def __init__(
        self,
        avg_customer_value: float = 1000.0,
        retention_cost: float = 100.0,
        acquisition_cost: float = 500.0,
        avg_customer_lifetime_months: int = 36
    ):
        self.avg_customer_value = avg_customer_value
        self.retention_cost = retention_cost
        self.acquisition_cost = acquisition_cost
        self.avg_customer_lifetime_months = avg_customer_lifetime_months
    
    def calculate_retention_roi(
        self,
        true_positives: int,
        false_positives: int,
        false_negatives: int,
        retention_success_rate: float = 0.7
    ) -> Dict[str, float]:
        customers_retained = int(true_positives * retention_success_rate)
        avg_clv = (self.avg_customer_value * self.avg_customer_lifetime_months / 12)
        value_saved = customers_retained * avg_clv
        campaign_cost = (true_positives + false_positives) * self.retention_cost
        missed_churn_cost = false_negatives * (avg_clv + self.acquisition_cost)
        net_benefit = value_saved - campaign_cost
        roi = (net_benefit / campaign_cost * 100) if campaign_cost > 0 else 0
        
        return {
            'customers_retained': customers_retained,
            'value_saved': value_saved,
            'campaign_cost': campaign_cost,
            'net_benefit': net_benefit,
            'roi_percentage': roi
        }
