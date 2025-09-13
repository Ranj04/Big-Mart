"""
Utility functions for Big Mart data processing.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path


def load_data(filepath=None):
    """Load CSV data from filepath. If no filepath provided, loads default train data."""
    if filepath is None:
        filepath = raw_path("Train Big Mart.csv")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    return pd.read_csv(filepath)


def raw_path(filename):
    """Get path to file in data/raw directory."""
    return Path("data/raw") / filename


def processed_path(filename):
    """Get path to file in data/processed directory."""
    return Path("data/processed") / filename


def preprocess_data(data, is_train=True):
    """
    Preprocess Big Mart data for machine learning.
    
    Args:
        data: DataFrame with Big Mart data
        is_train: Boolean indicating if this is training data (has target variable)
    
    Returns:
        X: Feature matrix
        y: Target vector (only if is_train=True)
    """
    # Create a copy to avoid modifying original data
    df = data.copy()
    
    # Handle missing values in Item_Weight
    df['Item_Weight'].fillna(df['Item_Weight'].mean(), inplace=True)
    
    # Handle missing values in Outlet_Size
    df['Outlet_Size'].fillna('Unknown', inplace=True)
    
    # Clean Item_Fat_Content
    df['Item_Fat_Content'] = df['Item_Fat_Content'].replace({
        'LF': 'Low Fat',
        'low fat': 'Low Fat',
        'reg': 'Regular'
    })
    
    # Create new features
    df['Item_Visibility_Mean'] = df.groupby('Item_Type')['Item_Visibility'].transform('mean')
    df['Item_Visibility_Ratio'] = df['Item_Visibility'] / df['Item_Visibility_Mean']
    
    # Create price categories
    df['Price_Category'] = pd.cut(df['Item_MRP'], bins=3, labels=['Low', 'Medium', 'High'])
    
    # Create outlet age
    df['Outlet_Age'] = 2023 - df['Outlet_Establishment_Year']
    
    if is_train:
        # Separate features and target
        target_col = 'Item_Outlet_Sales'
        feature_cols = [col for col in df.columns if col != target_col]
        
        X = df[feature_cols]
        y = df[target_col]
        
        return X, y
    else:
        # For test data, return all columns as features
        return df


def create_submission(predictions, test_data, filename='submission.csv'):
    """Create submission file for competition."""
    submission = pd.DataFrame({
        'Item_Identifier': test_data['Item_Identifier'],
        'Outlet_Identifier': test_data['Outlet_Identifier'],
        'Item_Outlet_Sales': predictions
    })
    
    os.makedirs('data/processed', exist_ok=True)
    submission.to_csv(f'data/processed/{filename}', index=False)
    
    return submission
