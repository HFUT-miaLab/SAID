"""
Data processing module for TCGA dataset splitting and preparation.

This module provides utilities for:
- Splitting datasets into training and testing sets
- Counting data distribution by mutation status
- Handling cross-validation fold assignments
"""

from .train_test_datasets_split import count_rows_num, select_data_by_rules

__all__ = ['count_rows_num', 'select_data_by_rules']
