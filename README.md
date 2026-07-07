# UPI Fraud Detection System

A comprehensive machine learning system for detecting fraudulent UPI (Unified Payments Interface) transactions using Random Forest with SMOTE oversampling.

## 🎯 Features

- **Real-time Fraud Detection**: Single transaction scoring with risk assessment
- **Batch Analysis**: Process multiple transactions from CSV files
- **Interactive Web App**: Streamlit-based dashboard for fraud monitoring
- **Power BI Template**: Ready-to-use dashboard template for business intelligence
- **Model Explainability**: Feature importance and risk factor identification
- **Comprehensive Evaluation**: ROC-AUC, Precision-Recall, Confusion Matrix

## 🏗️ Architecture

```
upi-fraud-detector/
├── data/                    # Raw and processed data
├── models/                  # Trained models and artifacts
├── notebooks/               # Jupyter notebooks for data generation
├── powerbi/                 # Power BI dashboard template
├── src/                     # Source code
│   ├── data_preprocessing.py # Data cleaning, feature engineering, preprocessing
│   ├── model.py             # Random Forest model with SMOTE
│   └── train.py                   # train.py            # Training pipeline script
├── streamlit_app/           # Streamlit web application
│   └── app.py               # Main Streamlit app
├── tests/                   # Unit tests
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Dataset

Open and run the Jupyter notebook:
```bash
jupyter notebook notebooks/generate_dataset.ipynb
```

This creates `data/upi_transactions.csv` with 100,000 synthetic transactions.

### 3. Train the Model

```bash
python src/train.py
```

Options:
```bash
# With hyperparameter tuning (slower but better)
python src/train.py --tune-hyperparams

# Without SMOTE
python src/train.py --no-smote

# Custom data path
python src/train.py --data-path ../data/my_transactions.csv
```

### 4. Run the Web Application

```bash
streamlit run streamlit_app/app.py
```

Access at: http://localhost:8501

## 📊 Model Details

### Algorithm
- **Random Forest Classifier** with 200 estimators
- **SMOTE** (Synthetic Minority Oversampling Technique) for class imbalance
- **RobustScaler** for feature scaling
- **Label Encoding** for categorical variables

### Features (30+)
- **Transaction**: amount, type, status, merchant category
- **User**: avg_txn_amount, txn_amount_zscore, device_change, new_beneficiary
- **Velocity**: txn_velocity_1h, txn_velocity_24h, velocity_ratio
- **Temporal**: hour, day_of_week, is_weekend, is_night, is_business_hours
- **Geographic**: sender_state, receiver_state, cross_state
- **Device/Network**: device_type, network_type, upi_app
- **Risk Scores**: merchant_risk_score, upi_app_risk, bank_risk
- **Engineered**: amount_log, amount_sqrt, amount_deviation, amount_zscore_abs

### Fraud Patterns Detected
1. **Account Takeover** - Unusual device/location, high velocity
2. **Social Engineering** - High amount, new beneficiary, pressure tactics
3. **Merchant Fraud** - High-risk merchants, fake QR codes
4. **SIM Swap** - Device change, new beneficiary, odd hours
5. **QR Code Scam** - Collect requests, high amount
6. **Refund Fraud** - Refund transactions, new merchants
7. **AutoPay Fraud** - Recurring payments, amount manipulation

## 📈 Performance Metrics

Expected performance on test set (2% fraud rate):
- **ROC-AUC**: ~0.95
- **Precision**: ~0.87
- **Recall**: ~0.82
- **F1-Score**: ~0.84
- **Specificity**: ~0.99

## 🔧 Configuration

### Model Parameters (in `src/model.py`)
```python
default_params = {
    'n_estimators': 200,
    'max_depth': 15,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'class_weight': 'balanced_subsample',
}
```

### Preprocessing Options (in `src/data_preprocessing.py`)
- SMOTE oversampling (default)
- Random undersampling
- Combined SMOTE + undersampling

## 📱 Streamlit App Features

### Single Transaction Check
- Interactive form with all transaction fields
- Quick-fill buttons for legitimate/fraudulent samples
- Real-time fraud probability with gauge chart
- Risk factor identification

### Batch Analysis
- CSV upload for bulk processing
- Risk level categorization (Low/Medium/High)
- Downloadable results
- Summary statistics and visualizations

### Model Performance Dashboard
- Key metrics cards
- Confusion matrix
- Feature importance chart
- ROC and Precision-Recall curves
- Classification report

## 📊 Power BI Dashboard

The `powerbi/dashboard_template.json` provides a complete dashboard template with:

1. **Overview** - KPI cards for total transactions, fraud rate, risk levels
2. **Fraud Trends** - Time series, hourly/daily patterns
3. **Risk Analysis** - Risk distribution, merchant/category/app analysis
4. **Geographic Analysis** - State-wise fraud maps, cross-state matrix
5. **Model Performance** - Metrics, confusion matrix, feature importance, ROC/PR curves
6. **Transaction Details** - Drill-down tables for high-risk and all transactions

### To Use in Power BI:
1. Open Power BI Desktop
2. Get Data → CSV → Select `data/fraud_analysis_results.csv`
3. Import `models/feature_importance.csv` and `models/evaluation_results.json`
4. Create measures and calculated columns as defined in the template
5. Build visuals following the template structure

## 🧪 Testing

```bash
# Run unit tests
python -m pytest tests/

# Test preprocessing
python -c "
from src.data_preprocessing import UPIDataPreprocessor
preprocessor = UPIDataPreprocessor()
print('Preprocessing module OK')
"

# Test model
python -c "
from src.model import UPIFraudModel
model = UPIFraudModel()
print('Model module OK')
"
```

## 📝 API Usage

### Programmatic Prediction
```python
from src.model import UPIFraudModel
from src.data_preprocessing import UPIDataPreprocessor
import pandas as pd

# Load model and preprocessor
model = UPIFraudModel()
model.load_model('../models/fraud_model.pkl')

preprocessor = UPIDataPreprocessor()
preprocessor.load_preprocessor('../models/preprocessor.pkl')

# Prepare transaction data
transaction = {
    'amount': 50000,
    'merchant_category': 'Electronics',
    'transaction_type': 'P2M',
    'upi_app': 'WhatsApp Pay',
    'bank_name': 'Yes Bank',
    'sender_state': 'Delhi',
    'receiver_state': 'Karnataka',
    'device_type': 'Android',
    'network_type': 'WiFi',
    'txn_velocity_1h': 15,
    'txn_velocity_24h': 50,
    'merchant_risk_score': 0.85,
    'avg_txn_amount': 3500,
    'txn_amount_zscore': 12.5,
    'device_change': 1,
    'new_beneficiary': 1,
    'transaction_status': 'SUCCESS'
}

# Preprocess
df = pd.DataFrame([transaction])
df['timestamp'] = pd.Timestamp.now()
df['transaction_id'] = 'TXN_123'

df = preprocessor.clean_data(df)
df = preprocessor.engineer_features(df)
df = preprocessor.encode_categorical(df, fit=False)
X, _ = preprocessor.select_features(df)
X = preprocessor.scale_features(X, fit=False)

# Ensure all features
for col in preprocessor.feature_columns:
    if col not in X.columns:
        X[col] = 0
X = X[preprocessor.feature_columns]

# Predict
fraud_prob = model.predict_proba(X)[0]
prediction = model.predict(X)[0]

print(f"Fraud Probability: {fraud_prob:.2%}")
print(f"Prediction: {'FRAUD' if prediction == 1 else 'LEGITIMATE'}")
```

## 🔒 Security Considerations

- Model trained on **synthetic data** - retrain with real data for production
- Implement **model monitoring** for drift detection
- Use **A/B testing** before full deployment
- Ensure **regulatory compliance** (RBI guidelines for UPI)
- Add **audit logging** for all predictions
- Implement **rate limiting** for API endpoints

## 📚 Documentation

- `notebooks/generate_dataset.ipynb` - Dataset generation with 8 fraud patterns
- `src/data_preprocessing.py` - Complete preprocessing pipeline
- `src/model.py` - Model training, evaluation, and persistence
- `src/train.py` - End-to-end training script
- `streamlit_app/app.py` - Web application
- `powerbi/dashboard_template.json` - Power BI template

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This is a **demonstration system** trained on synthetic data. For production use:
- Retrain with real historical transaction data
- Implement proper model monitoring and alerting
- Conduct thorough security and compliance reviews
- Perform A/B testing before deployment
- Ensure adherence to financial regulations

## 🙏 Acknowledgments

- scikit-learn for machine learning algorithms
- imbalanced-learn for SMOTE implementation
- Streamlit for the web framework
- Plotly for interactive visualizations
- Power BI for business intelligence template

---

**Built with ❤️ for UPI Fraud Detection**