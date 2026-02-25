"""
AgriSense - Crop Yield Prediction Model Training Script
This script trains a RandomForestRegressor to predict crop yield based on
environmental and soil parameters.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
import os

def load_and_preprocess_data(data_path):
    """
    Load and preprocess the crop dataset.
    
    Args:
        data_path (str): Path to the CSV file
        
    Returns:
        tuple: Preprocessed features (X), target (y), and label encoder
    """
    # Load dataset
    df = pd.read_csv(data_path)
    
    print(f"Dataset loaded: {len(df)} samples")
    print(f"Columns: {list(df.columns)}")
    
    # Handle null values if any
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print(f"Null values found: \n{null_counts[null_counts > 0]}")
        # Fill null values with median for numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
        print("Null values filled with median")
    else:
        print("No null values found")
    
    # Encode crop column
    label_encoder = LabelEncoder()
    df['crop_encoded'] = label_encoder.fit_transform(df['crop'])
    
    print(f"\nCrop encoding: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")
    
    # Prepare features and target
    feature_columns = ['crop_encoded', 'rainfall', 'temperature', 'nitrogen', 
                       'phosphorus', 'potassium', 'ph']
    target_column = 'yield'
    
    X = df[feature_columns]
    y = df[target_column]
    
    return X, y, label_encoder


def train_model(X, y):
    """
    Train RandomForestRegressor model.
    
    Args:
        X (DataFrame): Feature matrix
        y (Series): Target variable
        
    Returns:
        tuple: Trained model, X_test, y_test
    """
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
    
    # Initialize RandomForestRegressor
    model = RandomForestRegressor(
        n_estimators=100,      # Number of trees
        max_depth=15,          # Maximum depth of trees
        min_samples_split=5,   # Minimum samples required to split
        min_samples_leaf=2,    # Minimum samples required at leaf node
        random_state=42,       # For reproducibility
        n_jobs=-1              # Use all available cores
    )
    
    # Train the model
    print("\nTraining RandomForestRegressor...")
    model.fit(X_train, y_train)
    print("Training completed!")
    
    return model, X_test, y_test


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test targets
        
    Returns:
        dict: Evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    # Calculate RMSE
    rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
    
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"R² Score (Coefficient of Determination): {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f} quintals/hectare")
    print(f"Root Mean Square Error (RMSE): {rmse:.2f} quintals/hectare")
    print("="*50)
    
    # Feature importance
    feature_names = ['Crop', 'Rainfall', 'Temperature', 'Nitrogen', 
                     'Phosphorus', 'Potassium', 'pH']
    importances = model.feature_importances_
    
    print("\nFeature Importance:")
    for name, importance in sorted(zip(feature_names, importances), 
                                    key=lambda x: x[1], reverse=True):
        print(f"  {name}: {importance:.4f}")
    
    return {
        'r2_score': r2,
        'mae': mae,
        'rmse': rmse,
        'feature_importance': dict(zip(feature_names, importances))
    }


def save_model(model, label_encoder, model_dir):
    """
    Save the trained model and label encoder.
    
    Args:
        model: Trained model
        label_encoder: Fitted label encoder
        model_dir (str): Directory to save models
    """
    # Create directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(model_dir, 'yield_prediction_model.pkl')
    joblib.dump(model, model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Save label encoder
    encoder_path = os.path.join(model_dir, 'label_encoder.pkl')
    joblib.dump(label_encoder, encoder_path)
    print(f"Label encoder saved to: {encoder_path}")


def main():
    """
    Main function to execute model training pipeline.
    """
    print("="*60)
    print("AGRISENSE - CROP YIELD PREDICTION MODEL TRAINING")
    print("="*60)
    
    # Define paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data', 'sample_crop_data.csv')
    model_dir = current_dir
    
    # Load and preprocess data
    X, y, label_encoder = load_and_preprocess_data(data_path)
    
    # Train model
    model, X_test, y_test = train_model(X, y)
    
    # Evaluate model
    metrics = evaluate_model(model, X_test, y_test)
    
    # Save model
    save_model(model, label_encoder, model_dir)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    return model, metrics


if __name__ == "__main__":
    main()
