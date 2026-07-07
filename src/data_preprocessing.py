"""
Data Preprocessing Module for UPI Fraud Detection

This module handles data loading, cleaning, feature engineering,
and preprocessing for the UPI fraud detection pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path):
    """Resolve a path relative to the project root when needed."""
    if path is None:
        return None
    path = os.path.expanduser(str(path))
    if os.path.isabs(path):
        return path
    if os.path.exists(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


class UPIDataPreprocessor:
    """
    Preprocessing pipeline for UPI fraud detection dataset.
    Handles categorical encoding, feature scaling, and class imbalance.
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.label_encoders = {}
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.target_column = 'is_fraud'
        self.fraud_pattern_column = 'fraud_pattern'
        
    def load_data(self, filepath):
        """Load dataset from CSV file."""
        filepath = resolve_path(filepath)
        df = pd.read_csv(filepath)
        print(f"Loaded dataset with shape: {df.shape}")
        print(f"Fraud rate: {df[self.target_column].mean():.4f}")
        return df
    
    def clean_data(self, df):
        """Clean and validate the dataset."""
        df = df.copy()
        
        # Remove duplicate transactions
        initial_shape = df.shape[0]
        df = df.drop_duplicates(subset=['transaction_id'])
        print(f"Removed {initial_shape - df.shape[0]} duplicate transactions")
        
        # Handle missing values
        if df.isnull().sum().sum() > 0:
            print(f"Found {df.isnull().sum().sum()} missing values")
            # Fill numeric columns with median
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            # Fill categorical columns with mode
            categorical_cols = df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
        
        # Ensure timestamp is datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        return df
    
    def engineer_features(self, df):
        """Create additional engineered features."""
        df = df.copy()
        
        # Time-based features
        if 'timestamp' in df.columns:
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['day_of_month'] = df['timestamp'].dt.day
            df['month'] = df['timestamp'].dt.month
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
            df['is_night'] = df['hour'].isin(list(range(0, 6)) + list(range(22, 24))).astype(int)
            df['is_business_hours'] = df['hour'].between(9, 18).astype(int)
        
        # Amount-based features
        if 'amount' in df.columns:
            df['amount_log'] = np.log1p(df['amount'])
            df['amount_sqrt'] = np.sqrt(df['amount'])
            # Amount bins
            df['amount_bin'] = pd.qcut(df['amount'], q=10, labels=False, duplicates='drop')
        
        # Velocity features
        if 'txn_velocity_1h' in df.columns and 'txn_velocity_24h' in df.columns:
            df['velocity_ratio'] = df['txn_velocity_1h'] / (df['txn_velocity_24h'] + 1)
            df['high_velocity_1h'] = (df['txn_velocity_1h'] > df['txn_velocity_1h'].quantile(0.95)).astype(int)
            df['high_velocity_24h'] = (df['txn_velocity_24h'] > df['txn_velocity_24h'].quantile(0.95)).astype(int)
        
        # Amount deviation from user average
        if 'amount' in df.columns and 'avg_txn_amount' in df.columns:
            df['amount_deviation'] = (df['amount'] - df['avg_txn_amount']) / (df['avg_txn_amount'] + 1)
            df['amount_zscore_abs'] = df['txn_amount_zscore'].abs()
        
        # Cross-state transaction
        if 'sender_state' in df.columns and 'receiver_state' in df.columns:
            df['cross_state'] = (df['sender_state'] != df['receiver_state']).astype(int)
        
        # Device change flag
        if 'device_change' in df.columns:
            df['device_change'] = df['device_change'].astype(int)
        
        # New beneficiary flag
        if 'new_beneficiary' in df.columns:
            df['new_beneficiary'] = df['new_beneficiary'].astype(int)
        
        # Merchant risk categories
        if 'merchant_risk_score' in df.columns:
            df['merchant_high_risk'] = (df['merchant_risk_score'] > 0.7).astype(int)
            df['merchant_medium_risk'] = ((df['merchant_risk_score'] > 0.3) & (df['merchant_risk_score'] <= 0.7)).astype(int)
        
        # Transaction status
        if 'transaction_status' in df.columns:
            df['txn_failed'] = (df['transaction_status'] == 'FAILED').astype(int)
            df['txn_pending'] = (df['transaction_status'] == 'PENDING').astype(int)
        
        # UPI app risk (some apps might be riskier)
        if 'upi_app' in df.columns:
            app_risk = {
                'PhonePe': 0.1, 'Google Pay': 0.1, 'Paytm': 0.15,
                'BHIM': 0.05, 'Amazon Pay': 0.1, 'WhatsApp Pay': 0.2,
                'Mobikwik': 0.25, 'Freecharge': 0.3
            }
            df['upi_app_risk'] = df['upi_app'].map(app_risk).fillna(0.15)
        
        # Bank risk (some banks might have higher fraud rates)
        if 'bank_name' in df.columns:
            bank_risk = {
                'SBI': 0.1, 'HDFC': 0.08, 'ICICI': 0.08, 'Axis': 0.1,
                'Kotak': 0.08, 'PNB': 0.12, 'BOB': 0.12, 'Canara': 0.12,
                'Union Bank': 0.12, 'Indian Bank': 0.12, 'Yes Bank': 0.15,
                'IDFC': 0.1, 'Federal': 0.1, 'IndusInd': 0.12, 'RBL': 0.15,
                'Bandhan': 0.12, 'AU Small Finance': 0.15, 'Equitas': 0.15
            }
            df['bank_risk'] = df['bank_name'].map(bank_risk).fillna(0.12)
        
        return df
    
    def encode_categorical(self, df, fit=True):
        """Encode categorical variables using Label Encoding."""
        df = df.copy()
        
        categorical_columns = [
            'merchant_category', 'transaction_type', 'upi_app', 'bank_name',
            'sender_state', 'receiver_state', 'device_type', 'network_type',
            'transaction_status'
        ]
        
        # Only encode columns that exist
        categorical_columns = [col for col in categorical_columns if col in df.columns]
        
        for col in categorical_columns:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    # Handle unseen categories
                    df[col] = df[col].astype(str).apply(
                        lambda x: le.transform([x])[0] if x in le.classes_ else -1
                    )
                else:
                    # If encoder not found, use simple hash encoding
                    df[col] = df[col].astype(str).apply(hash) % 1000
        
        return df
    
    def select_features(self, df):
        """Select features for modeling."""
        # Columns to exclude
        exclude_columns = [
            'transaction_id', 'timestamp', self.target_column, 
            self.fraud_pattern_column, 'fraud_pattern'
        ]
        
        # Select numeric columns only
        feature_columns = [col for col in df.columns 
                          if col not in exclude_columns 
                          and df[col].dtype in ['int64', 'float64', 'int32', 'float32', 'int8', 'int16']]
        
        self.feature_columns = feature_columns
        return df[feature_columns], df[self.target_column] if self.target_column in df.columns else None
    
    def scale_features(self, X, fit=True):
        """Scale numerical features using RobustScaler."""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    def handle_imbalance(self, X, y, method='smote'):
        """Handle class imbalance using SMOTE or undersampling."""
        if method == 'smote':
            smote = SMOTE(random_state=self.random_state, k_neighbors=5)
            X_resampled, y_resampled = smote.fit_resample(X, y)
        elif method == 'undersample':
            undersampler = RandomUnderSampler(random_state=self.random_state)
            X_resampled, y_resampled = undersampler.fit_resample(X, y)
        elif method == 'smote_undersample':
            # Combine SMOTE with undersampling
            over = SMOTE(sampling_strategy=0.3, random_state=self.random_state)
            under = RandomUnderSampler(sampling_strategy=0.5, random_state=self.random_state)
            pipeline = ImbPipeline([('over', over), ('under', under)])
            X_resampled, y_resampled = pipeline.fit_resample(X, y)
        else:
            return X, y
        
        print(f"Original class distribution: {np.bincount(y)}")
        print(f"Resampled class distribution: {np.bincount(y_resampled)}")
        return X_resampled, y_resampled
    
    def split_data(self, X, y, test_size=0.2, val_size=0.1):
        """Split data into train, validation, and test sets."""
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=self.random_state, stratify=y_temp
        )
        
        print(f"Train set: {X_train.shape[0]} samples ({y_train.mean():.4f} fraud rate)")
        print(f"Val set: {X_val.shape[0]} samples ({y_val.mean():.4f} fraud rate)")
        print(f"Test set: {X_test.shape[0]} samples ({y_test.mean():.4f} fraud rate)")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def fit_transform(self, filepath, handle_imbalance=True, imbalance_method='smote'):
        """Complete preprocessing pipeline: load, clean, engineer, encode, scale, split."""
        # Load and clean
        df = self.load_data(filepath)
        df = self.clean_data(df)
        
        # Feature engineering
        df = self.engineer_features(df)
        
        # Encode categorical
        df = self.encode_categorical(df, fit=True)
        
        # Select features
        X, y = self.select_features(df)
        
        # Scale features
        X = self.scale_features(X, fit=True)
        
        # Handle imbalance
        if handle_imbalance and y is not None:
            X, y = self.handle_imbalance(X, y, method=imbalance_method)
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(X, y)
        
        return {
            'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
            'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
            'feature_columns': self.feature_columns,
            'label_encoders': self.label_encoders,
            'scaler': self.scaler
        }
    
    def transform(self, filepath):
        """Transform new data using fitted preprocessors."""
        df = self.load_data(filepath)
        df = self.clean_data(df)
        df = self.engineer_features(df)
        df = self.encode_categorical(df, fit=False)
        X, _ = self.select_features(df)
        X = self.scale_features(X, fit=False)
        return X
    
    def save_preprocessor(self, filepath):
        """Save fitted preprocessors to disk."""
        filepath = resolve_path(filepath)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column
        }, filepath)
        print(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath):
        """Load fitted preprocessors from disk."""
        filepath = resolve_path(filepath)
        data = joblib.load(filepath)
        self.label_encoders = data['label_encoders']
        self.scaler = data['scaler']
        self.feature_columns = data['feature_columns']
        self.target_column = data['target_column']
        print(f"Preprocessor loaded from {filepath}")


def preprocess_pipeline(data_path, output_dir='../models', handle_imbalance=True):
    """
    Run the complete preprocessing pipeline and save artifacts.
    
    Args:
        data_path: Path to the raw CSV data
        output_dir: Directory to save preprocessor and processed data
        handle_imbalance: Whether to apply SMOTE
    
    Returns:
        Dictionary with train/val/test splits
    """
    output_dir = resolve_path(output_dir)
    data_path = resolve_path(data_path)
    preprocessor = UPIDataPreprocessor(random_state=42)
    
    # Run preprocessing
    data_splits = preprocessor.fit_transform(
        data_path, 
        handle_imbalance=handle_imbalance,
        imbalance_method='smote'
    )
    
    # Save preprocessor
    preprocessor.save_preprocessor(os.path.join(output_dir, 'preprocessor.pkl'))
    
    # Save processed data splits
    os.makedirs(output_dir, exist_ok=True)
    for key, value in data_splits.items():
        if isinstance(value, (pd.DataFrame, pd.Series)):
            value.to_csv(os.path.join(output_dir, f'{key}.csv'), index=False)
        elif isinstance(value, np.ndarray):
            np.save(os.path.join(output_dir, f'{key}.npy'), value)
    
    # Save feature columns
    with open(os.path.join(output_dir, 'feature_columns.txt'), 'w') as f:
        f.write('\n'.join(data_splits['feature_columns']))
    
    print(f"\nPreprocessing complete! Artifacts saved to {output_dir}")
    return data_splits


if __name__ == '__main__':
    # Run preprocessing pipeline
    data_path = '../data/upi_transactions.csv'
    if os.path.exists(data_path):
        preprocess_pipeline(data_path)
    else:
        print(f"Data file not found at {data_path}")
        print("Please run the generate_dataset.ipynb notebook first.")