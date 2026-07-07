"""
Streamlit Web Application for UPI Fraud Detection

This application provides an interactive interface for:
- Single transaction fraud prediction
- Batch transaction analysis
- Model performance visualization
- Feature importance exploration
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import json
import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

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

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_preprocessing import UPIDataPreprocessor
from model import UPIFraudModel


# Page configuration
st.set_page_config(
    page_title="UPI Fraud Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .fraud-alert {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .fraud-high {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .safe-transaction {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_preprocessor(model_path='models/fraud_model.pkl', 
                                 preprocessor_path='models/preprocessor.pkl'):
    """Load trained model and preprocessor."""
    model_path = resolve_path(model_path)
    preprocessor_path = resolve_path(preprocessor_path)
    try:
        model = UPIFraudModel()
        model.load_model(model_path)
        
        preprocessor = UPIDataPreprocessor()
        preprocessor.load_preprocessor(preprocessor_path)
        
        return model, preprocessor, True
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, False


@st.cache_data
def load_evaluation_results(eval_path='models/evaluation_results.json'):
    """Load evaluation results."""
    eval_path = resolve_path(eval_path)
    try:
        with open(eval_path, 'r') as f:
            return json.load(f)
    except:
        return None


@st.cache_data
def load_feature_importance(fi_path='models/feature_importance.csv'):
    """Load feature importance."""
    fi_path = resolve_path(fi_path)
    try:
        return pd.read_csv(fi_path)
    except:
        return None


def create_sample_transaction():
    """Create a sample transaction for demonstration."""
    return {
        'amount': 5000.0,
        'merchant_category': 'Food Delivery',
        'transaction_type': 'P2M',
        'upi_app': 'PhonePe',
        'bank_name': 'HDFC',
        'sender_state': 'Maharashtra',
        'receiver_state': 'Maharashtra',
        'device_type': 'Android',
        'network_type': '4G',
        'txn_velocity_1h': 2,
        'txn_velocity_24h': 10,
        'merchant_risk_score': 0.15,
        'avg_txn_amount': 3500.0,
        'txn_amount_zscore': 0.5,
        'device_change': 0,
        'new_beneficiary': 0,
        'transaction_status': 'SUCCESS'
    }


def create_fraudulent_sample():
    """Create a sample fraudulent transaction for demonstration."""
    return {
        'amount': 45000.0,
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
        'avg_txn_amount': 3500.0,
        'txn_amount_zscore': 12.5,
        'device_change': 1,
        'new_beneficiary': 1,
        'transaction_status': 'SUCCESS'
    }


def predict_single_transaction(model, preprocessor, transaction_data):
    """Predict fraud probability for a single transaction."""
    # Convert to DataFrame
    df = pd.DataFrame([transaction_data])
    
    # Add timestamp for feature engineering
    df['timestamp'] = pd.Timestamp.now()
    df['transaction_id'] = 'TXN_DEMO_' + str(np.random.randint(100000, 999999))
    
    # Preprocess
    df = preprocessor.clean_data(df)
    df = preprocessor.engineer_features(df)
    df = preprocessor.encode_categorical(df, fit=False)
    X, _ = preprocessor.select_features(df)
    X = preprocessor.scale_features(X, fit=False)
    
    # Ensure all feature columns are present
    for col in preprocessor.feature_columns:
        if col not in X.columns:
            X[col] = 0
    X = X[preprocessor.feature_columns]
    
    # Predict
    fraud_prob = model.predict_proba(X)[0]
    prediction = model.predict(X)[0]
    
    return fraud_prob, prediction, X


def display_prediction_result(fraud_prob, prediction):
    """Display prediction result with appropriate styling."""
    if fraud_prob >= 0.7:
        st.markdown(f"""
        <div class="fraud-high">
            <h3>🚨 HIGH FRAUD RISK DETECTED</h3>
            <p><strong>Fraud Probability: {fraud_prob:.2%}</strong></p>
            <p>This transaction shows strong indicators of fraudulent activity.</p>
            <p><strong>Recommendation:</strong> Block transaction and verify with user.</p>
        </div>
        """, unsafe_allow_html=True)
    elif fraud_prob >= 0.3:
        st.markdown(f"""
        <div class="fraud-alert">
            <h3>⚠️ SUSPICIOUS TRANSACTION</h3>
            <p><strong>Fraud Probability: {fraud_prob:.2%}</strong></p>
            <p>This transaction has some suspicious characteristics.</p>
            <p><strong>Recommendation:</strong> Additional verification required.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="safe-transaction">
            <h3>✅ TRANSACTION APPEARS LEGITIMATE</h3>
            <p><strong>Fraud Probability: {fraud_prob:.2%}</strong></p>
            <p>This transaction follows normal patterns.</p>
            <p><strong>Recommendation:</strong> Process normally.</p>
        </div>
        """, unsafe_allow_html=True)


def plot_gauge_chart(probability):
    """Create a gauge chart for fraud probability."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Fraud Probability (%)"},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkred" if probability > 0.7 else "orange" if probability > 0.3 else "green"},
            'steps': [
                {'range': [0, 30], 'color': "lightgreen"},
                {'range': [30, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "lightcoral"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_feature_importance(fi_df, top_n=15):
    """Plot feature importance."""
    if fi_df is None or fi_df.empty:
        return None
    
    top_features = fi_df.head(top_n).sort_values('importance', ascending=True)
    
    fig = px.bar(
        top_features, 
        x='importance', 
        y='feature',
        orientation='h',
        title=f'Top {top_n} Feature Importance',
        labels={'importance': 'Importance Score', 'feature': 'Feature'},
        color='importance',
        color_continuous_scale='Blues'
    )
    fig.update_layout(height=500, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_confusion_matrix(cm):
    """Plot confusion matrix."""
    if not cm:
        return None
    
    fig = go.Figure(data=go.Heatmap(
        z=[[cm.get('tn', 0), cm.get('fp', 0)], 
           [cm.get('fn', 0), cm.get('tp', 0)]],
        x=['Predicted Legitimate', 'Predicted Fraud'],
        y=['Actual Legitimate', 'Actual Fraud'],
        colorscale='Blues',
        text=[[cm.get('tn', 0), cm.get('fp', 0)], 
              [cm.get('fn', 0), cm.get('tp', 0)]],
        texttemplate="%{text}",
        textfont={"size": 16},
        showscale=True
    ))
    fig.update_layout(
        title='Confusion Matrix',
        height=400,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig


def plot_roc_curve(roc_data):
    """Plot ROC curve."""
    if not roc_data:
        return None
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=roc_data['fpr'], 
        y=roc_data['tpr'],
        mode='lines',
        name=f'ROC Curve (AUC = {roc_data.get("auc", 0):.3f})',
        line=dict(color='blue', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], 
        y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='red', width=1, dash='dash')
    ))
    fig.update_layout(
        title='ROC Curve',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        height=400,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig


def plot_pr_curve(pr_data):
    """Plot Precision-Recall curve."""
    if not pr_data:
        return None
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pr_data['recall'], 
        y=pr_data['precision'],
        mode='lines',
        name=f'PR Curve (AP = {pr_data.get("avg_precision", 0):.3f})',
        line=dict(color='green', width=2)
    ))
    fig.update_layout(
        title='Precision-Recall Curve',
        xaxis_title='Recall',
        yaxis_title='Precision',
        height=400,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig


# Main App
def main():
    # Header
    st.markdown('<h1 class="main-header">🛡️ UPI Fraud Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666;">Real-time fraud detection for UPI transactions using Machine Learning</p>', unsafe_allow_html=True)
    
    # Load model and preprocessor
    model, preprocessor, model_loaded = load_model_and_preprocessor()
    eval_results = load_evaluation_results()
    fi_df = load_feature_importance()
    
    if not model_loaded:
        st.error("⚠️ Model not found! Please train the model first by running:")
        st.code("python src/train.py")
        st.stop()
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["🔍 Single Transaction Check", "📊 Batch Analysis", "📈 Model Performance", "ℹ️ About"]
    )
    
    # Model info in sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Information")
    if eval_results and 'metrics' in eval_results:
        metrics = eval_results['metrics']
        st.sidebar.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
        st.sidebar.metric("F1-Score", f"{metrics.get('f1', 0):.3f}")
        st.sidebar.metric("Precision", f"{metrics.get('precision', 0):.3f}")
        st.sidebar.metric("Recall", f"{metrics.get('recall', 0):.3f}")
    
    # Page: Single Transaction Check
    if page == "🔍 Single Transaction Check":
        st.markdown('<h2 class="sub-header">Single Transaction Fraud Check</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### Enter Transaction Details")
            
            # Quick fill buttons
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button("📝 Fill Legitimate Sample"):
                    sample = create_sample_transaction()
                    for key, value in sample.items():
                        st.session_state[key] = value
                    st.rerun()
            with btn_col2:
                if st.button("🚨 Fill Fraudulent Sample"):
                    sample = create_fraudulent_sample()
                    for key, value in sample.items():
                        st.session_state[key] = value
                    st.rerun()
            
            # Transaction form
            with st.form("transaction_form"):
                # Amount
                amount = st.number_input(
                    "Transaction Amount (₹)", 
                    min_value=1.0, 
                    max_value=500000.0, 
                    value=st.session_state.get('amount', 5000.0),
                    step=100.0
                )
                
                # Categorical fields
                merchant_category = st.selectbox(
                    "Merchant Category",
                    ['Grocery', 'Food Delivery', 'Transport', 'Shopping', 'Entertainment',
                     'Utilities', 'Healthcare', 'Education', 'Travel', 'Fuel',
                     'Electronics', 'Fashion', 'Home Services', 'Insurance', 'Investment',
                     'Gaming', 'Donations', 'P2P Transfer', 'Bill Payment', 'Recharge'],
                    index=['Grocery', 'Food Delivery', 'Transport', 'Shopping', 'Entertainment',
                           'Utilities', 'Healthcare', 'Education', 'Travel', 'Fuel',
                           'Electronics', 'Fashion', 'Home Services', 'Insurance', 'Investment',
                           'Gaming', 'Donations', 'P2P Transfer', 'Bill Payment', 'Recharge'].index(
                        st.session_state.get('merchant_category', 'Food Delivery'))
                )
                
                transaction_type = st.selectbox(
                    "Transaction Type",
                    ['P2P', 'P2M', 'Collect Request', 'Refund', 'AutoPay'],
                    index=['P2P', 'P2M', 'Collect Request', 'Refund', 'AutoPay'].index(
                        st.session_state.get('transaction_type', 'P2M'))
                )
                
                upi_app = st.selectbox(
                    "UPI App",
                    ['PhonePe', 'Google Pay', 'Paytm', 'BHIM', 'Amazon Pay', 'WhatsApp Pay', 'Mobikwik', 'Freecharge'],
                    index=['PhonePe', 'Google Pay', 'Paytm', 'BHIM', 'Amazon Pay', 'WhatsApp Pay', 'Mobikwik', 'Freecharge'].index(
                        st.session_state.get('upi_app', 'PhonePe'))
                )
                
                bank_name = st.selectbox(
                    "Bank Name",
                    ['SBI', 'HDFC', 'ICICI', 'Axis', 'Kotak', 'PNB', 'BOB', 'Canara', 
                     'Union Bank', 'Indian Bank', 'Yes Bank', 'IDFC', 'Federal', 'IndusInd', 
                     'RBL', 'Bandhan', 'AU Small Finance', 'Equitas'],
                    index=['SBI', 'HDFC', 'ICICI', 'Axis', 'Kotak', 'PNB', 'BOB', 'Canara', 
                           'Union Bank', 'Indian Bank', 'Yes Bank', 'IDFC', 'Federal', 'IndusInd', 
                           'RBL', 'Bandhan', 'AU Small Finance', 'Equitas'].index(
                        st.session_state.get('bank_name', 'HDFC'))
                )
                
                sender_state = st.selectbox(
                    "Sender State",
                    ['Maharashtra', 'Delhi', 'Karnataka', 'Tamil Nadu', 'Gujarat',
                     'Uttar Pradesh', 'West Bengal', 'Rajasthan', 'Andhra Pradesh', 'Telangana',
                     'Madhya Pradesh', 'Kerala', 'Bihar', 'Odisha', 'Punjab',
                     'Haryana', 'Assam', 'Chhattisgarh', 'Jharkhand', 'Uttarakhand',
                     'Himachal Pradesh', 'Goa', 'Tripura', 'Meghalaya', 'Manipur',
                     'Nagaland', 'Arunachal Pradesh', 'Mizoram', 'Sikkim'],
                    index=['Maharashtra', 'Delhi', 'Karnataka', 'Tamil Nadu', 'Gujarat',
                           'Uttar Pradesh', 'West Bengal', 'Rajasthan', 'Andhra Pradesh', 'Telangana',
                           'Madhya Pradesh', 'Kerala', 'Bihar', 'Odisha', 'Punjab',
                           'Haryana', 'Assam', 'Chhattisgarh', 'Jharkhand', 'Uttarakhand',
                           'Himachal Pradesh', 'Goa', 'Tripura', 'Meghalaya', 'Manipur',
                           'Nagaland', 'Arunachal Pradesh', 'Mizoram', 'Sikkim'].index(
                        st.session_state.get('sender_state', 'Maharashtra'))
                )
                
                receiver_state = st.selectbox(
                    "Receiver State",
                    ['Maharashtra', 'Delhi', 'Karnataka', 'Tamil Nadu', 'Gujarat',
                     'Uttar Pradesh', 'West Bengal', 'Rajasthan', 'Andhra Pradesh', 'Telangana',
                     'Madhya Pradesh', 'Kerala', 'Bihar', 'Odisha', 'Punjab',
                     'Haryana', 'Assam', 'Chhattisgarh', 'Jharkhand', 'Uttarakhand',
                     'Himachal Pradesh', 'Goa', 'Tripura', 'Meghalaya', 'Manipur',
                     'Nagaland', 'Arunachal Pradesh', 'Mizoram', 'Sikkim'],
                    index=['Maharashtra', 'Delhi', 'Karnataka', 'Tamil Nadu', 'Gujarat',
                           'Uttar Pradesh', 'West Bengal', 'Rajasthan', 'Andhra Pradesh', 'Telangana',
                           'Madhya Pradesh', 'Kerala', 'Bihar', 'Odisha', 'Punjab',
                           'Haryana', 'Assam', 'Chhattisgarh', 'Jharkhand', 'Uttarakhand',
                           'Himachal Pradesh', 'Goa', 'Tripura', 'Meghalaya', 'Manipur',
                           'Nagaland', 'Arunachal Pradesh', 'Mizoram', 'Sikkim'].index(
                        st.session_state.get('receiver_state', 'Maharashtra'))
                )
                
                device_type = st.selectbox(
                    "Device Type",
                    ['Android', 'iOS', 'Web', 'Feature Phone'],
                    index=['Android', 'iOS', 'Web', 'Feature Phone'].index(
                        st.session_state.get('device_type', 'Android'))
                )
                
                network_type = st.selectbox(
                    "Network Type",
                    ['4G', '5G', 'WiFi', '3G', '2G'],
                    index=['4G', '5G', 'WiFi', '3G', '2G'].index(
                        st.session_state.get('network_type', '4G'))
                )
                
                # Advanced fields in expander
                with st.expander("Advanced Features (Optional)"):
                    txn_velocity_1h = st.number_input(
                        "Transactions in Last Hour", 
                        min_value=0, max_value=100, 
                        value=st.session_state.get('txn_velocity_1h', 2)
                    )
                    txn_velocity_24h = st.number_input(
                        "Transactions in Last 24 Hours", 
                        min_value=0, max_value=500, 
                        value=st.session_state.get('txn_velocity_24h', 10)
                    )
                    merchant_risk_score = st.slider(
                        "Merchant Risk Score", 
                        0.0, 1.0, 
                        st.session_state.get('merchant_risk_score', 0.15), 
                        0.01
                    )
                    avg_txn_amount = st.number_input(
                        "User Average Transaction Amount", 
                        min_value=1.0, 
                        value=st.session_state.get('avg_txn_amount', 3500.0)
                    )
                    txn_amount_zscore = st.number_input(
                        "Transaction Amount Z-Score", 
                        value=st.session_state.get('txn_amount_zscore', 0.5)
                    )
                    device_change = st.selectbox(
                        "Device Changed Recently", 
                        [0, 1], 
                        index=st.session_state.get('device_change', 0)
                    )
                    new_beneficiary = st.selectbox(
                        "New Beneficiary", 
                        [0, 1], 
                        index=st.session_state.get('new_beneficiary', 0)
                    )
                    transaction_status = st.selectbox(
                        "Transaction Status",
                        ['SUCCESS', 'FAILED', 'PENDING'],
                        index=['SUCCESS', 'FAILED', 'PENDING'].index(
                            st.session_state.get('transaction_status', 'SUCCESS'))
                    )
                
                submitted = st.form_submit_button("🔍 Check for Fraud", type="primary")
        
        with col2:
            st.markdown("### Prediction Result")
            
            if submitted:
                transaction_data = {
                    'amount': amount,
                    'merchant_category': merchant_category,
                    'transaction_type': transaction_type,
                    'upi_app': upi_app,
                    'bank_name': bank_name,
                    'sender_state': sender_state,
                    'receiver_state': receiver_state,
                    'device_type': device_type,
                    'network_type': network_type,
                    'txn_velocity_1h': txn_velocity_1h if 'txn_velocity_1h' in locals() else 2,
                    'txn_velocity_24h': txn_velocity_24h if 'txn_velocity_24h' in locals() else 10,
                    'merchant_risk_score': merchant_risk_score if 'merchant_risk_score' in locals() else 0.15,
                    'avg_txn_amount': avg_txn_amount if 'avg_txn_amount' in locals() else 3500.0,
                    'txn_amount_zscore': txn_amount_zscore if 'txn_amount_zscore' in locals() else 0.5,
                    'device_change': device_change if 'device_change' in locals() else 0,
                    'new_beneficiary': new_beneficiary if 'new_beneficiary' in locals() else 0,
                    'transaction_status': transaction_status if 'transaction_status' in locals() else 'SUCCESS'
                }
                
                with st.spinner("Analyzing transaction..."):
                    fraud_prob, prediction, X = predict_single_transaction(model, preprocessor, transaction_data)
                
                # Display result
                display_prediction_result(fraud_prob, prediction)
                
                # Gauge chart
                st.plotly_chart(plot_gauge_chart(fraud_prob), use_container_width=True)
                
                # Key risk factors
                st.markdown("### Key Risk Factors")
                risk_factors = []
                if transaction_data['amount'] > 10000:
                    risk_factors.append(f"💰 High amount: ₹{transaction_data['amount']:,.2f}")
                if transaction_data['new_beneficiary'] == 1:
                    risk_factors.append("👤 New beneficiary")
                if transaction_data['device_change'] == 1:
                    risk_factors.append("📱 Device change detected")
                if transaction_data['cross_state'] if 'cross_state' in transaction_data else transaction_data['sender_state'] != transaction_data['receiver_state']:
                    risk_factors.append(f"🗺️ Cross-state: {transaction_data['sender_state']} → {transaction_data['receiver_state']}")
                if transaction_data['txn_velocity_1h'] > 10:
                    risk_factors.append(f"⚡ High velocity: {transaction_data['txn_velocity_1h']} txns/hour")
                if transaction_data['merchant_risk_score'] > 0.5:
                    risk_factors.append(f"🏪 High merchant risk: {transaction_data['merchant_risk_score']:.2f}")
                if transaction_data['txn_amount_zscore'] > 3:
                    risk_factors.append(f"📊 Unusual amount (z-score: {transaction_data['txn_amount_zscore']:.1f})")
                
                if risk_factors:
                    for factor in risk_factors:
                        st.warning(factor)
                else:
                    st.success("No major risk factors detected")
    
    # Page: Batch Analysis
    elif page == "📊 Batch Analysis":
        st.markdown('<h2 class="sub-header">Batch Transaction Analysis</h2>', unsafe_allow_html=True)
        
        st.markdown("Upload a CSV file with transaction data for batch fraud detection.")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"Loaded {len(df)} transactions")
                
                # Show preview
                st.markdown("### Data Preview")
                st.dataframe(df.head(10))
                
                # Check required columns
                required_cols = ['amount', 'merchant_category', 'transaction_type', 'upi_app', 
                                'bank_name', 'sender_state', 'receiver_state', 'device_type', 
                                'network_type', 'txn_velocity_1h', 'txn_velocity_24h',
                                'merchant_risk_score', 'avg_txn_amount', 'txn_amount_zscore',
                                'device_change', 'new_beneficiary', 'transaction_status']
                
                missing_cols = [col for col in required_cols if col not in df.columns]
                if missing_cols:
                    st.warning(f"Missing columns: {missing_cols}. Some features will use default values.")
                
                if st.button("🔍 Analyze All Transactions", type="primary"):
                    with st.spinner("Processing transactions..."):
                        # Add required columns if missing
                        for col in required_cols:
                            if col not in df.columns:
                                if col in ['txn_velocity_1h', 'txn_velocity_24h']:
                                    df[col] = 2
                                elif col == 'merchant_risk_score':
                                    df[col] = 0.15
                                elif col == 'avg_txn_amount':
                                    df[col] = df['amount'].median() if 'amount' in df.columns else 3500
                                elif col == 'txn_amount_zscore':
                                    df[col] = 0.5
                                elif col in ['device_change', 'new_beneficiary']:
                                    df[col] = 0
                                elif col == 'transaction_status':
                                    df[col] = 'SUCCESS'
                        
                        # Add timestamp and transaction_id
                        df['timestamp'] = pd.Timestamp.now()
                        df['transaction_id'] = ['TXN_BATCH_' + str(i) for i in range(len(df))]
                        
                        # Preprocess
                        df_clean = preprocessor.clean_data(df)
                        df_clean = preprocessor.engineer_features(df_clean)
                        df_clean = preprocessor.encode_categorical(df_clean, fit=False)
                        X, _ = preprocessor.select_features(df_clean)
                        X = preprocessor.scale_features(X, fit=False)
                        
                        # Ensure all feature columns
                        for col in preprocessor.feature_columns:
                            if col not in X.columns:
                                X[col] = 0
                        X = X[preprocessor.feature_columns]
                        
                        # Predict
                        fraud_probs = model.predict_proba(X)
                        predictions = model.predict(X)
                        
                        # Add results to dataframe
                        df['fraud_probability'] = fraud_probs
                        df['is_fraud_predicted'] = predictions
                        df['risk_level'] = pd.cut(fraud_probs, 
                                                  bins=[0, 0.3, 0.7, 1.0], 
                                                  labels=['Low', 'Medium', 'High'])
                    
                    st.success("Analysis complete!")
                    
                    # Summary metrics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Transactions", len(df))
                    with col2:
                        st.metric("High Risk", len(df[df['risk_level'] == 'High']))
                    with col3:
                        st.metric("Medium Risk", len(df[df['risk_level'] == 'Medium']))
                    with col4:
                        st.metric("Low Risk", len(df[df['risk_level'] == 'Low']))
                    
                    # Risk distribution chart
                    risk_counts = df['risk_level'].value_counts()
                    fig = px.pie(values=risk_counts.values, names=risk_counts.index, 
                                title='Risk Level Distribution',
                                color_discrete_map={'Low': 'green', 'Medium': 'orange', 'High': 'red'})
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Results table
                    st.markdown("### Detailed Results")
                    display_cols = ['transaction_id', 'amount', 'merchant_category', 'transaction_type',
                                   'fraud_probability', 'is_fraud_predicted', 'risk_level']
                    available_cols = [c for c in display_cols if c in df.columns]
                    st.dataframe(df[available_cols].sort_values('fraud_probability', ascending=False))
                    
                    # Download button
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name='fraud_analysis_results.csv',
                        mime='text/csv'
                    )
                    
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    # Page: Model Performance
    elif page == "📈 Model Performance":
        st.markdown('<h2 class="sub-header">Model Performance Dashboard</h2>', unsafe_allow_html=True)
        
        if eval_results is None:
            st.warning("Evaluation results not found. Please train the model first.")
        else:
            metrics = eval_results.get('metrics', {})
            cm = eval_results.get('confusion_matrix', {})
            
            # Key metrics row
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
            with col2:
                st.metric("Avg Precision", f"{metrics.get('avg_precision', 0):.3f}")
            with col3:
                st.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
            with col4:
                st.metric("F1-Score", f"{metrics.get('f1', 0):.3f}")
            with col5:
                st.metric("Specificity", f"{eval_results.get('specificity', 0):.3f}")
            
            # Second row
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Precision", f"{metrics.get('precision', 0):.3f}")
            with col2:
                st.metric("Recall", f"{metrics.get('recall', 0):.3f}")
            with col3:
                st.metric("FPR", f"{eval_results.get('fpr', 0):.3f}")
            with col4:
                st.metric("FNR", f"{eval_results.get('fnr', 0):.3f}")
            
            # Charts
            chart_col1, chart_col2 = st.columns(2)
            
            with chart_col1:
                # Confusion Matrix
                if cm:
                    st.plotly_chart(plot_confusion_matrix(cm), use_container_width=True)
            
            with chart_col2:
                # Feature Importance
                if fi_df is not None:
                    st.plotly_chart(plot_feature_importance(fi_df), use_container_width=True)
            
            # ROC and PR curves
            chart_col3, chart_col4 = st.columns(2)
            
            with chart_col3:
                if 'roc_curve' in eval_results:
                    st.plotly_chart(plot_roc_curve(eval_results['roc_curve']), use_container_width=True)
            
            with chart_col4:
                if 'pr_curve' in eval_results:
                    st.plotly_chart(plot_pr_curve(eval_results['pr_curve']), use_container_width=True)
            
            # Classification Report
            if 'classification_report' in eval_results:
                st.markdown("### Detailed Classification Report")
                report_df = pd.DataFrame(eval_results['classification_report']).T
                st.dataframe(report_df.style.format({'precision': '{:.3f}', 'recall': '{:.3f}', 
                                                      'f1-score': '{:.3f}', 'support': '{:.0f}'}))
    
    # Page: About
    elif page == "ℹ️ About":
        st.markdown('<h2 class="sub-header">About UPI Fraud Detection System</h2>', unsafe_allow_html=True)
        
        st.markdown("""
        ### Overview
        This system detects fraudulent UPI (Unified Payments Interface) transactions using a 
        Random Forest classifier trained on synthetic but realistic transaction data.
        
        ### Model Details
        - **Algorithm**: Random Forest with SMOTE oversampling
        - **Features**: 30+ engineered features including transaction amount, velocity, 
          device patterns, merchant risk, and user behavior
        - **Training Data**: 100,000 synthetic transactions (2% fraud rate)
        - **Fraud Patterns**: Account takeover, social engineering, merchant fraud, 
          SIM swap, QR code scam, collect request fraud, refund fraud, AutoPay fraud
        
        ### Key Features
        - **Real-time Prediction**: Single transaction fraud scoring
        - **Batch Analysis**: Process multiple transactions from CSV
        - **Explainability**: Feature importance and risk factor identification
        - **Performance Monitoring**: ROC-AUC, Precision-Recall, Confusion Matrix
        
        ### Risk Factors Detected
        - Unusually high transaction amounts
        - New beneficiaries
        - Device changes
        - Cross-state transactions
        - High transaction velocity
        - High-risk merchant categories
        - Transactions at unusual hours
        - Deviations from user's typical spending pattern
        
        ### Technical Stack
        - **Backend**: Python, scikit-learn, imbalanced-learn
        - **Frontend**: Streamlit, Plotly
        - **Data Processing**: Pandas, NumPy
        - **Model Persistence**: Joblib
        
        ### Usage
        1. Train the model: `python src/train.py`
        2. Run the app: `streamlit run streamlit_app/app.py`
        3. Access at: http://localhost:8501
        
        ### Disclaimer
        This is a demonstration system trained on synthetic data. For production use,
        retrain with real historical transaction data and implement proper model 
        monitoring, A/B testing, and regulatory compliance.
        """)


if __name__ == '__main__':
    main()