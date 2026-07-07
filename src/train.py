"""
Training Script for UPI Fraud Detection

This script runs the complete training pipeline:
1. Data preprocessing
2. Model training with Random Forest + SMOTE
3. Model evaluation
4. Save all artifacts
"""

import os
import sys
from pathlib import Path
import argparse
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__)))

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path):
    """Resolve paths relative to the project root when needed."""
    if path is None:
        return None
    path = os.path.expanduser(str(path))
    if os.path.isabs(path):
        return path
    if os.path.exists(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))

from data_preprocessing import preprocess_pipeline, UPIDataPreprocessor
from model import train_model_pipeline, UPIFraudModel


def main():
    parser = argparse.ArgumentParser(description='Train UPI Fraud Detection Model')
    parser.add_argument('--data-path', type=str, default='data/upi_transactions.csv',
                        help='Path to the raw transaction data CSV')
    parser.add_argument('--output-dir', type=str, default='models',
                        help='Directory to save model and artifacts')
    parser.add_argument('--tune-hyperparams', action='store_true',
                        help='Perform hyperparameter tuning (slower but better results)')
    parser.add_argument('--no-smote', action='store_true',
                        help='Disable SMOTE oversampling')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Test set size (default: 0.2)')
    parser.add_argument('--val-size', type=float, default=0.1,
                        help='Validation set size (default: 0.1)')
    parser.add_argument('--random-state', type=int, default=42,
                        help='Random state for reproducibility')
    
    args = parser.parse_args()
    args.data_path = resolve_path(args.data_path)
    args.output_dir = resolve_path(args.output_dir)
    
    print("=" * 60)
    print("UPI FRAUD DETECTION - MODEL TRAINING PIPELINE")
    print("=" * 60)
    print(f"Data path: {args.data_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"Hyperparameter tuning: {args.tune_hyperparams}")
    print(f"Use SMOTE: {not args.no_smote}")
    print(f"Test size: {args.test_size}")
    print(f"Validation size: {args.val_size}")
    print(f"Random state: {args.random_state}")
    print("=" * 60)
    
    # Check if data exists
    if not os.path.exists(args.data_path):
        print(f"\nERROR: Data file not found at {args.data_path}")
        print("Please run the generate_dataset.ipynb notebook first to generate the dataset.")
        sys.exit(1)
    
    # Step 1: Preprocessing
    print("\n[1/3] PREPROCESSING DATA...")
    print("-" * 40)
    
    data_splits = preprocess_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        handle_imbalance=not args.no_smote
    )
    
    print(f"\nPreprocessing complete!")
    print(f"  Train samples: {len(data_splits['X_train'])}")
    print(f"  Val samples: {len(data_splits['X_val'])}")
    print(f"  Test samples: {len(data_splits['X_test'])}")
    print(f"  Features: {len(data_splits['feature_columns'])}")
    
    # Step 2: Model Training
    print("\n[2/3] TRAINING MODEL...")
    print("-" * 40)
    
    model = train_model_pipeline(
        data_splits=data_splits,
        output_dir=args.output_dir,
        tune_hyperparams=args.tune_hyperparams
    )
    
    # Step 3: Final Evaluation Summary
    print("\n[3/3] FINAL EVALUATION...")
    print("-" * 40)
    
    # Load evaluation results
    eval_path = os.path.join(args.output_dir, 'evaluation_results.json')
    if os.path.exists(eval_path):
        import json
        with open(eval_path, 'r') as f:
            eval_results = json.load(f)
        
        metrics = eval_results.get('metrics', {})
        cm = eval_results.get('confusion_matrix', {})
        
        print(f"\n=== TEST SET PERFORMANCE ===")
        print(f"ROC-AUC:        {metrics.get('roc_auc', 0):.4f}")
        print(f"Average Precision: {metrics.get('avg_precision', 0):.4f}")
        print(f"Accuracy:       {metrics.get('accuracy', 0):.4f}")
        print(f"Precision:      {metrics.get('precision', 0):.4f}")
        print(f"Recall:         {metrics.get('recall', 0):.4f}")
        print(f"F1-Score:       {metrics.get('f1', 0):.4f}")
        print(f"Specificity:    {eval_results.get('specificity', 0):.4f}")
        print(f"\nConfusion Matrix:")
        print(f"  True Negatives:  {cm.get('tn', 0)}")
        print(f"  False Positives: {cm.get('fp', 0)}")
        print(f"  False Negatives: {cm.get('fn', 0)}")
        print(f"  True Positives:  {cm.get('tp', 0)}")
    
    # Feature importance
    fi_path = os.path.join(args.output_dir, 'feature_importance.csv')
    if os.path.exists(fi_path):
        import pandas as pd
        fi = pd.read_csv(fi_path)
        print(f"\nTop 10 Most Important Features:")
        for i, row in fi.head(10).iterrows():
            print(f"  {i+1:2d}. {row['feature']:<30s} {row['importance']:.4f}")
    
    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"\nArtifacts saved to: {args.output_dir}")
    print(f"  - fraud_model.pkl (trained model)")
    print(f"  - preprocessor.pkl (data preprocessor)")
    print(f"  - evaluation_results.json (detailed metrics)")
    print(f"  - feature_importance.csv (feature rankings)")
    print(f"  - feature_columns.txt (feature list)")
    print(f"  - X_train.csv, X_val.csv, X_test.csv (processed data)")
    print(f"  - y_train.csv, y_val.csv, y_test.csv (labels)")
    print("\nNext steps:")
    print("  1. Run Streamlit app: streamlit run streamlit_app/app.py")
    print("  2. Or use the model programmatically:")
    print("     from src.model import UPIFraudModel")
    print("     model = UPIFraudModel()")
    print("     model.load_model('../models/fraud_model.pkl')")
    print("     predictions = model.predict_proba(new_data)")


if __name__ == '__main__':
    main()