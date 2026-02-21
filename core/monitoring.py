"""
Drift detection module using Evidently.
Monitors data drift and model performance degradation.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, List
from pathlib import Path
from datetime import datetime
from loguru import logger

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.test_suite import TestSuite
from evidently.test_preset import DataDriftTestPreset

class DriftDetector:
    """Detects data drift and model drift using Evidently."""
    
    def __init__(self, reference_data_path: str, reports_dir: str = "reports/drift"):
        self.reference_data = pd.read_csv(reference_data_path)
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_drift_report(self, current_data: pd.DataFrame, report_name: Optional[str] = None) -> str:
        if report_name is None:
            report_name = f"drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
        logger.info(f"Generating drift report: {report_name}")
        report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
        report.run(reference_data=self.reference_data, current_data=current_data)
        
        html_path = self.reports_dir / f"{report_name}.html"
        report.save_html(str(html_path))
        return str(html_path)
    
    def check_drift_alert(self, current_data: pd.DataFrame) -> Dict:
        test_suite = TestSuite(tests=[DataDriftTestPreset()])
        test_suite.run(reference_data=self.reference_data, current_data=current_data)
        results = test_suite.as_dict()
        passed = results["summary"]["all_passed"]
        return {
            "drift_detected": not passed,
            "timestamp": datetime.now().isoformat()
        }
