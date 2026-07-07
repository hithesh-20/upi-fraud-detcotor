"""
Model Training Module for UPI Fraud Detection

This module implements Random Forest model with SMOTE for fraud detection,
including training, evaluation, and model persistence.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, average_precision_score,
    f1_score, precision_score, recall_score, accuracy_score
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import os
import warnings
import json
from typing import Dict, Any, Tuple, Optional
warnings.filterwarnings('ignore')


class UPIFraudModel:
    """
    Random Forest model for UPI fraud detection with SMOTE handling.
    """
    
    def __init__(self, random_state: int = 42, n_jobs: int = -1):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = None
        self.pipeline = None
        self.feature_columns = None
        self.best_params = None
        self.training_history = {}
        
    def create_pipeline(self, use_smote: bool = True, **rf_params) -> ImbPipeline:
        """
        Create a pipeline with optional SMOTE and Random Forest.
        
        Args:
            use_smote: Whether to apply SMOTE oversampling
            **rf_params: Random Forest parameters
            
        Returns:
            Imbalanced-learn pipeline
        """
        steps = []
        
        if use_smote:
            steps.append(('smote', SMOTE(random_state=self.random_state, k_neighbors=5)))
        
        # Default Random Forest parameters optimized for fraud detection
        default_params = {
            'n_estimators': 200,
            'max_depth': 15,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'max_features': 'sqrt',
            'class_weight': 'balanced_subsample',
            'random_state': self.random_state,
            'n_jobs': self.n_jobs,
            'verbose': 0
        }
        default_params.update(rf_params)
        
        rf = RandomForestClassifier(**default_params)
        steps.append(('classifier', rf))
        
        return ImbPipeline(steps)
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
              X_val: pd.DataFrame = None, y_val: pd.Series = None,
              use_smote: bool = True, tune_hyperparams: bool = False) -> Dict[str, Any]:
        """
        Train the Random Forest model with optional hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            use_smote: Whether to use SMOTE in pipeline
            tune_hyperparams: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary with training results
        """
        self.feature_columns = X_train.columns.tolist()
        
        if tune_hyperparams:
            print("Performing hyperparameter tuning...")
            self.pipeline = self._tune_hyperparameters(X_train, y_train, use_smote)
        else:
            print("Training Random Forest model...")
            self.pipeline = self.create_pipeline(use_smote=use_smote)
            self.pipeline.fit(X_train, y_train)
        
        # Extract the trained classifier
        self.model = self.pipeline.named_steps['classifier']
        
        # Training metrics
        train_pred = self.pipeline.predict(X_train)
        train_pred_proba = self.pipeline.predict_proba(X_train)[:, 1]
        
        train_metrics = self._calculate_metrics(y_train, train_pred, train_pred_proba)
        
        results = {
            'train_metrics': train_metrics,
            'feature_importance': self.get_feature_importance()
        }
        
        # Validation metrics if provided
        if X_val is not None and y_val is not None:
            val_pred = self.pipeline.predict(X_val)
            val_pred_proba = self.pipeline.predict_proba(X_val)[:, 1]
            val_metrics = self._calculate_metrics(y_val, val_pred, val_pred_proba)
            results['val_metrics'] = val_metrics
            print(f"Validation ROC-AUC: {val_metrics['roc_auc']:.4f}")
            print(f"Validation F1-Score: {val_metrics['f1']:.4f}")
        
        self.training_history = results
        return results
    
    def _tune_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series, 
                              use_smote: bool) -> ImbPipeline:
        """Perform hyperparameter tuning using GridSearchCV."""
        
        param_grid = {
            'classifier__n_estimators': [100, 200, 300],
            'classifier__max_depth': [10, 15, 20, None],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4],
            'classifier__max_features': ['sqrt', 'log2', None],
        }
        
        pipeline = self.create_pipeline(use_smote=use_smote)
        
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        
        grid_search = GridSearchCV(
            pipeline, param_grid, cv=cv, scoring='roc_auc',
            n_jobs=self.n_jobs, verbose=1, return_train_score=True
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")
        
        self.best_params = grid_search.best_params_
        return grid_search.best_estimator_
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                           y_pred_proba: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics."""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'avg_precision': average_precision_score(y_true, y_pred_proba),
        }
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Evaluate model on test set with detailed metrics.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary with evaluation results
        """
        if self.pipeline is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        y_pred = self.pipeline.predict(X_test)
        y_pred_proba = self.pipeline.predict_proba(X_test)[:, 1]
        
        # Basic metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Additional metrics
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        
        # ROC and PR curves data
        fpr_curve, tpr_curve, roc_thresholds = roc_curve(y_test, y_pred_proba)
        precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_test, y_pred_proba)
        
        results = {
            'metrics': metrics,
            'confusion_matrix': {
                'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
            },
            'specificity': specificity,
            'npv': npv,
            'fpr': fpr,
            'fnr': fnr,
            'classification_report': report,
            'roc_curve': {
                'fpr': fpr_curve.tolist(),
                'tpr': tpr_curve.tolist(),
                'thresholds': roc_thresholds.tolist()
            },
            'pr_curve': {
                'precision': precision_curve.tolist(),
                'recall': recall_curve.tolist(),
                'thresholds': pr_thresholds.tolist()
            },
            'feature_importance': self.get_feature_importance()
        }
        
        return results
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get feature importance from trained model."""
        if self.model is None:
            return pd.DataFrame()
        
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data."""
        if self.pipeline is None:
            raise ValueError("Model not trained yet. Call train() first.")
        return self.pipeline.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities on new data."""
        if self.pipeline is None:
            raise ValueError("Model not trained yet. Call train() first.")
        return self.pipeline.predict_proba(X)[:, 1]
    
    def save_model(self, filepath: str):
        """Save trained model to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'pipeline': self.pipeline,
            'feature_columns': self.feature_columns,
            'best_params': self.best_params,
            'training_history': self.training_history
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model from disk."""
        data = joblib.load(filepath)
        self.pipeline = data['pipeline']
        self.feature_columns = data['feature_columns']
        self.best_params = data['best_params']
        self.training_history = data['training_history']
        self.model = self.pipeline.named_steps['classifier']
        print(f"Model loaded from {filepath}")


def train_model_pipeline(data_splits: Dict, output_dir: str = '../models',
                         tune_hyperparams: bool = False) -> UPIFraudModel:
    """
    Complete model training pipeline.
    
    Args:
        data_splits: Dictionary with X_train, X_val, X_test, y_train, y_val, y_test
        output_dir: Directory to save model
        tune_hyperparams: Whether to perform hyperparameter tuning
        
    Returns:
        Trained UPIFraudModel instance
    """
    model = UPIFraudModel(random_state=42)
    
    # Train model
    train_results = model.train(
        data_splits['X_train'], data_splits['y_train'],
        data_splits.get('X_val'), data_splits.get('y_val'),
        use_smote=True,
        tune_hyperparams=tune_hyperparams
    )
    
    # Evaluate on test set
    test_results = model.evaluate(data_splits['X_test'], data_splits['y_test'])
    
    # Save model
    model.save_model(os.path.join(output_dir, 'fraud_model.pkl'))
    
    # Save evaluation results
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'evaluation_results.json'), 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for key, value in test_results.items():
            if isinstance(value, dict):
                serializable_results[key] = {
                    k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in value.items()
                }
            elif isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            elif isinstance(value, pd.DataFrame):
                serializable_results[key] = value.to_dict('records')
            else:
                serializable_results[key] = value
        json.dump(serializable_results, f, indent=2, default=str)
    
    # Save feature importance
    feature_importance = model.get_feature_importance()
    feature_importance.to_csv(os.path.join(output_dir, 'feature_importance.csv'), index=False)
    
    print("\n=== Model Training Complete ===")
    print(f"Test ROC-AUC: {test_results['metrics']['roc_auc']:.4f}")
    print(f"Test F1-Score: {test_results['metrics']['f1']:.4f}")
    print(f"Test Precision: {test_results['metrics']['precision']:.4f}")
    print(f"Test Recall: {test_results['metrics']['recall']:.4f}")
    print(f"Model saved to {output_dir}/fraud_model.pkl")
    
    return model


if __name__ == '__main__':
    # This would be run after preprocessing
    print("Model training module ready.")
    print("Import and use train_model_pipeline() after preprocessing.")