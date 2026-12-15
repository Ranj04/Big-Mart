"""
Big Mart Sales Prediction - Baseline Model
Predicts Item_Outlet_Sales using scikit-learn pipeline with cross-validation.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import os
import sys

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_data, preprocess_data, raw_path, processed_path, clean_frame


def build_pipeline(X):
    """Create a baseline ML pipeline for Big Mart sales prediction."""
    
    # Define numeric and categorical columns
    numeric_features = ['Item_Weight', 'Item_Visibility', 'Item_MRP']
    categorical_features = ['Item_Fat_Content', 'Item_Type', 'Outlet_Identifier', 
                          'Outlet_Establishment_Year', 'Outlet_Size', 'Outlet_Location_Type', 
                          'Outlet_Type']
    
    # Create preprocessing steps
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    # Create the full pipeline
    # The 'clean' step applies the same raw-data cleanup at fit and predict time,
    # so callers (CLI, Streamlit, API) can pass raw rows straight in.
    pipeline = Pipeline(steps=[
        ('clean', FunctionTransformer(clean_frame)),
        ('pre', preprocessor),
        ('model', RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    
    return pipeline


def main():
    """Main function to run the baseline model."""
    print("Big Mart Sales Prediction - Baseline Model")
    print("=" * 50)
    
    # Load data
    print("Loading data...")
    train_data = load_data()
    test_data = load_data(raw_path('Test Big Mart.csv'))
    
    print(f"Train data shape: {train_data.shape}")
    print(f"Test data shape: {test_data.shape}")
    
    # Preprocess data
    print("Preprocessing data...")
    X_train, y_train = preprocess_data(train_data, is_train=True)
    X_test = preprocess_data(test_data, is_train=False)
    
    print(f"Features shape: {X_train.shape}")
    print(f"Target shape: {y_train.shape}")
    
    # Create and train baseline model
    print("Training baseline model...")
    pipeline = build_pipeline(X_train)
    
    # Cross-validation
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='neg_mean_squared_error')
    rmse_scores = np.sqrt(-cv_scores)
    
    print(f"Cross-validation RMSE scores: {rmse_scores}")
    print(f"Mean RMSE: {rmse_scores.mean():.4f} (+/- {rmse_scores.std() * 2:.4f})")
    
    # Train final model
    pipeline.fit(X_train, y_train)
    
    # Make predictions on test set
    print("Making predictions on test set...")
    predictions = pipeline.predict(X_test)
    
    # Create submission file
    submission = pd.DataFrame({
        'Item_Identifier': test_data['Item_Identifier'],
        'Outlet_Identifier': test_data['Outlet_Identifier'],
        'Item_Outlet_Sales': predictions
    })
    
    # Save predictions
    out_path = processed_path('baseline_predictions.csv')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)
    print(f"Predictions saved to {out_path}")
    
    print("Baseline model training completed!")


if __name__ == "__main__":
    main()
