"""
Utility functions for Big Mart data processing.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

# Project root (the BigMart/ folder), so paths work from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def load_data(filepath=None):
    """Load CSV data from filepath. If no filepath provided, loads default train data."""
    if filepath is None:
        filepath = raw_path("Train Big Mart.csv")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    return pd.read_csv(filepath)


FAT_CONTENT_MAP = {"LF": "Low Fat", "low fat": "Low Fat", "reg": "Regular"}


def clean_frame(df):
    """Harmonise raw Big Mart rows the same way for training and prediction.

    - maps Item_Fat_Content spellings (LF, low fat, reg) to Low Fat / Regular;
    - treats Item_Visibility == 0 as missing, so the imputer fills it.
    Returns a new DataFrame; columns that are absent are left alone.
    """
    df = df.copy()
    if "Item_Fat_Content" in df.columns:
        df["Item_Fat_Content"] = df["Item_Fat_Content"].replace(FAT_CONTENT_MAP)
    if "Item_Visibility" in df.columns:
        vis = pd.to_numeric(df["Item_Visibility"], errors="coerce")
        df["Item_Visibility"] = vis.mask(vis == 0)
    return df


def raw_path(filename):
    """Get path to file in data/raw directory."""
    return RAW_DIR / filename


def processed_path(filename):
    """Get path to file in data/processed directory."""
    return PROCESSED_DIR / filename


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
    df['Item_Weight'] = df['Item_Weight'].fillna(df['Item_Weight'].mean())
    
    # Handle missing values in Outlet_Size
    df['Outlet_Size'] = df['Outlet_Size'].fillna('Unknown')
    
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
    
    out_path = processed_path(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)
    
    return submission
