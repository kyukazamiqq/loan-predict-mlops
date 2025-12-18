"""
Streamlit Interactive Dashboard for Loan Prediction
"""

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json

# Page configuration
st.set_page_config(
    page_title="Loan Prediction System",
    page_icon="🏦",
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
        margin-bottom: 2rem;
    }
    .prediction-approved {
        background-color: #d4edda;
        border: 2px solid #28a745;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .prediction-rejected {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
</style>
""", unsafe_allow_html=True)

# API Configuration - Use environment variable or default
import os
DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")
API_URL = st.sidebar.text_input("API URL", value=DEFAULT_API_URL)

# Sidebar
st.sidebar.title("⚙️ Configuration")
st.sidebar.markdown("---")

# Check API Health
def check_api_health():
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

# Make prediction
def make_prediction(data):
    try:
        response = requests.post(f"{API_URL}/predict", json=data, timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.text}
    except Exception as e:
        return {"error": str(e)}

# Make batch prediction
def make_batch_prediction(applications):
    try:
        response = requests.post(
            f"{API_URL}/predict/batch", 
            json={"applications": applications}, 
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.text}
    except Exception as e:
        return {"error": str(e)}

# Get prediction with explanation
def get_prediction_explanation(data):
    try:
        response = requests.post(f"{API_URL}/predict/explain", json=data, timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.text}
    except Exception as e:
        return {"error": str(e)}

# API Status in sidebar
health = check_api_health()
if health:
    st.sidebar.success("✅ API Connected")
    st.sidebar.json(health)
else:
    st.sidebar.error("❌ API Not Connected")
    st.sidebar.info("Make sure the API is running at the specified URL")

# Main content
st.markdown('<h1 class="main-header">🏦 Loan Prediction System</h1>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📝 Single Prediction", "📊 Batch Prediction", "📈 Analytics", "ℹ️ About"])

# Tab 1: Single Prediction
with tab1:
    st.header("Single Loan Application Prediction")
    st.markdown("Fill in the applicant's information to get a loan approval prediction.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("👤 Personal Information")
        age = st.number_input("Age", min_value=18, max_value=100, value=35, help="Applicant's age")
        occupation_status = st.selectbox(
            "Occupation Status",
            options=["Employed", "Self-Employed", "Student", "Unemployed"],
            help="Current employment status"
        )
        years_employed = st.number_input("Years Employed", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
        annual_income = st.number_input("Annual Income ($)", min_value=0, max_value=500000, value=55000, step=1000)
    
    with col2:
        st.subheader("💳 Credit Information")
        credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=680)
        credit_history_years = st.number_input("Credit History (Years)", min_value=0.0, max_value=50.0, value=8.0, step=0.5)
        savings_assets = st.number_input("Savings & Assets ($)", min_value=0, max_value=1000000, value=15000, step=1000)
        current_debt = st.number_input("Current Debt ($)", min_value=0, max_value=500000, value=10000, step=1000)
    
    with col3:
        st.subheader("📋 Credit History")
        defaults_on_file = st.number_input("Defaults on File", min_value=0, max_value=10, value=0)
        delinquencies_last_2yrs = st.number_input("Delinquencies (Last 2 Years)", min_value=0, max_value=20, value=0)
        derogatory_marks = st.number_input("Derogatory Marks", min_value=0, max_value=10, value=0)
    
    st.markdown("---")
    
    col4, col5 = st.columns(2)
    
    with col4:
        st.subheader("💰 Loan Details")
        product_type = st.selectbox(
            "Product Type",
            options=["Personal Loan", "Credit Card", "Line of Credit"],
            help="Type of loan product"
        )
        loan_intent = st.selectbox(
            "Loan Intent",
            options=["Debt Consolidation", "Home Improvement", "Education", "Medical", "Business", "Personal"],
            help="Purpose of the loan"
        )
        loan_amount = st.number_input("Loan Amount ($)", min_value=0, max_value=200000, value=25000, step=1000)
        interest_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=30.0, value=12.5, step=0.5)
    
    with col5:
        st.subheader("📊 Financial Ratios")
        debt_to_income_ratio = st.slider("Debt to Income Ratio", min_value=0.0, max_value=1.0, value=0.18, step=0.01)
        loan_to_income_ratio = st.slider("Loan to Income Ratio", min_value=0.0, max_value=3.0, value=0.45, step=0.01)
        payment_to_income_ratio = st.slider("Payment to Income Ratio", min_value=0.0, max_value=1.0, value=0.15, step=0.01)
    
    st.markdown("---")
    
    # Prediction button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        predict_button = st.button("🔮 Predict Loan Status", use_container_width=True, type="primary")
    
    if predict_button:
        # Prepare data
        application_data = {
            "age": age,
            "occupation_status": occupation_status,
            "years_employed": years_employed,
            "annual_income": annual_income,
            "credit_score": credit_score,
            "credit_history_years": credit_history_years,
            "savings_assets": savings_assets,
            "current_debt": current_debt,
            "defaults_on_file": defaults_on_file,
            "delinquencies_last_2yrs": delinquencies_last_2yrs,
            "derogatory_marks": derogatory_marks,
            "product_type": product_type,
            "loan_intent": loan_intent,
            "loan_amount": loan_amount,
            "interest_rate": interest_rate,
            "debt_to_income_ratio": debt_to_income_ratio,
            "loan_to_income_ratio": loan_to_income_ratio,
            "payment_to_income_ratio": payment_to_income_ratio
        }
        
        with st.spinner("Making prediction..."):
            # Get prediction with explanation
            result = get_prediction_explanation(application_data)
        
        if "error" in result:
            st.error(f"Error: {result['error']}")
        else:
            st.markdown("---")
            st.subheader("🎯 Prediction Result")
            
            col_result1, col_result2, col_result3 = st.columns([1, 2, 1])
            
            with col_result2:
                if result['prediction'] == 1:
                    st.markdown("""
                    <div class="prediction-approved">
                        <h2>✅ APPROVED</h2>
                        <p style="font-size: 1.2rem;">Loan application is likely to be approved</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="prediction-rejected">
                        <h2>❌ REJECTED</h2>
                        <p style="font-size: 1.2rem;">Loan application is likely to be rejected</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("")
            
            # Metrics
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric("Approval Probability", f"{result['probability']:.1%}")
            with col_m2:
                st.metric("Confidence Level", result['confidence'])
            with col_m3:
                st.metric("Status", result['status'])
            
            # Probability gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result['probability'] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Approval Probability (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 30], 'color': "#ff6b6b"},
                        {'range': [30, 50], 'color': "#feca57"},
                        {'range': [50, 70], 'color': "#48dbfb"},
                        {'range': [70, 100], 'color': "#1dd1a1"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Feature importance explanation
            if 'explanation' in result and 'top_features' in result['explanation']:
                st.subheader("📊 Top Contributing Factors")
                features_df = pd.DataFrame(result['explanation']['top_features'])
                
                fig_features = px.bar(
                    features_df, 
                    x='importance', 
                    y='feature',
                    orientation='h',
                    title='Feature Importance',
                    labels={'importance': 'Importance Score', 'feature': 'Feature'}
                )
                fig_features.update_layout(height=400)
                st.plotly_chart(fig_features, use_container_width=True)

# Tab 2: Batch Prediction
with tab2:
    st.header("Batch Loan Application Prediction")
    st.markdown("Upload a CSV file with multiple loan applications or enter data manually.")
    
    upload_option = st.radio("Select input method:", ["Upload CSV", "Manual Entry"])
    
    if upload_option == "Upload CSV":
        st.markdown("""
        **CSV Format Required:**
        Your CSV should contain these columns:
        `age, occupation_status, years_employed, annual_income, credit_score, credit_history_years, 
        savings_assets, current_debt, defaults_on_file, delinquencies_last_2yrs, derogatory_marks, 
        product_type, loan_intent, loan_amount, interest_rate, debt_to_income_ratio, 
        loan_to_income_ratio, payment_to_income_ratio`
        """)
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.write("Preview of uploaded data:")
            st.dataframe(df.head())
            
            if st.button("🔮 Predict All", type="primary"):
                applications = df.to_dict('records')
                
                with st.spinner(f"Processing {len(applications)} applications..."):
                    result = make_batch_prediction(applications)
                
                if "error" in result:
                    st.error(f"Error: {result['error']}")
                else:
                    st.success(f"Processed {result['total_applications']} applications!")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Applications", result['total_applications'])
                    with col2:
                        st.metric("Approved", result['approved_count'], delta=f"{result['approved_count']/result['total_applications']:.1%}")
                    with col3:
                        st.metric("Rejected", result['rejected_count'], delta=f"-{result['rejected_count']/result['total_applications']:.1%}")
                    
                    # Results dataframe
                    results_df = pd.DataFrame(result['predictions'])
                    st.dataframe(results_df)
                    
                    # Download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        "📥 Download Results",
                        csv,
                        "predictions.csv",
                        "text/csv",
                        key='download-csv'
                    )
                    
                    # Visualization
                    fig = px.pie(
                        values=[result['approved_count'], result['rejected_count']],
                        names=['Approved', 'Rejected'],
                        title='Prediction Distribution',
                        color_discrete_sequence=['#1dd1a1', '#ff6b6b']
                    )
                    st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.info("Manual entry for batch prediction - Enter multiple applications")
        
        num_applications = st.number_input("Number of applications", min_value=1, max_value=10, value=3)
        
        applications = []
        for i in range(num_applications):
            with st.expander(f"Application {i+1}"):
                col1, col2 = st.columns(2)
                with col1:
                    app = {
                        "age": st.number_input(f"Age #{i+1}", min_value=18, max_value=100, value=35, key=f"age_{i}"),
                        "occupation_status": st.selectbox(f"Occupation #{i+1}", ["Employed", "Self-Employed", "Student"], key=f"occ_{i}"),
                        "years_employed": st.number_input(f"Years Employed #{i+1}", min_value=0.0, value=5.0, key=f"years_{i}"),
                        "annual_income": st.number_input(f"Annual Income #{i+1}", min_value=0, value=50000, key=f"income_{i}"),
                        "credit_score": st.number_input(f"Credit Score #{i+1}", min_value=300, max_value=850, value=650, key=f"credit_{i}"),
                        "credit_history_years": st.number_input(f"Credit History Years #{i+1}", min_value=0.0, value=5.0, key=f"history_{i}"),
                        "savings_assets": st.number_input(f"Savings #{i+1}", min_value=0, value=10000, key=f"savings_{i}"),
                        "current_debt": st.number_input(f"Current Debt #{i+1}", min_value=0, value=5000, key=f"debt_{i}"),
                        "defaults_on_file": st.number_input(f"Defaults #{i+1}", min_value=0, value=0, key=f"defaults_{i}"),
                    }
                with col2:
                    app.update({
                        "delinquencies_last_2yrs": st.number_input(f"Delinquencies #{i+1}", min_value=0, value=0, key=f"delinq_{i}"),
                        "derogatory_marks": st.number_input(f"Derogatory Marks #{i+1}", min_value=0, value=0, key=f"derog_{i}"),
                        "product_type": st.selectbox(f"Product Type #{i+1}", ["Personal Loan", "Credit Card", "Line of Credit"], key=f"prod_{i}"),
                        "loan_intent": st.selectbox(f"Loan Intent #{i+1}", ["Debt Consolidation", "Home Improvement", "Education", "Medical", "Business", "Personal"], key=f"intent_{i}"),
                        "loan_amount": st.number_input(f"Loan Amount #{i+1}", min_value=0, value=20000, key=f"amount_{i}"),
                        "interest_rate": st.number_input(f"Interest Rate #{i+1}", min_value=0.0, value=12.0, key=f"rate_{i}"),
                        "debt_to_income_ratio": st.number_input(f"DTI Ratio #{i+1}", min_value=0.0, max_value=1.0, value=0.2, key=f"dti_{i}"),
                        "loan_to_income_ratio": st.number_input(f"LTI Ratio #{i+1}", min_value=0.0, max_value=3.0, value=0.4, key=f"lti_{i}"),
                        "payment_to_income_ratio": st.number_input(f"PTI Ratio #{i+1}", min_value=0.0, max_value=1.0, value=0.15, key=f"pti_{i}"),
                    })
                applications.append(app)
        
        if st.button("🔮 Predict Batch", type="primary"):
            with st.spinner("Processing..."):
                result = make_batch_prediction(applications)
            
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                st.success("Predictions completed!")
                results_df = pd.DataFrame(result['predictions'])
                st.dataframe(results_df)

# Tab 3: Analytics
with tab3:
    st.header("📈 Model Analytics & Monitoring")
    
    if health and health.get('model_loaded'):
        # Get model info
        try:
            model_info = requests.get(f"{API_URL}/model/info", timeout=5).json()
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Model Type", model_info.get('model_type', 'N/A'))
            with col2:
                st.metric("Number of Features", model_info.get('n_features', 'N/A'))
            with col3:
                st.metric("Status", "Active ✅")
            
            # Feature names
            if model_info.get('feature_names'):
                st.subheader("📋 Model Features")
                features_df = pd.DataFrame({
                    'Feature': model_info['feature_names'],
                    'Index': range(len(model_info['feature_names']))
                })
                st.dataframe(features_df, use_container_width=True)
        except:
            st.warning("Could not retrieve model information")
        
        # Simulated monitoring data
        st.subheader("📊 Prediction Statistics (Demo)")
        
        # Demo chart
        dates = pd.date_range(start='2025-12-01', end='2025-12-18', freq='D')
        demo_data = pd.DataFrame({
            'date': dates,
            'total_predictions': [100 + i*10 + (i%3)*20 for i in range(len(dates))],
            'approved_rate': [0.55 + (i%5)*0.02 for i in range(len(dates))]
        })
        
        fig = px.line(demo_data, x='date', y='total_predictions', 
                     title='Daily Predictions Volume',
                     labels={'total_predictions': 'Predictions', 'date': 'Date'})
        st.plotly_chart(fig, use_container_width=True)
        
        fig2 = px.area(demo_data, x='date', y='approved_rate',
                      title='Approval Rate Over Time',
                      labels={'approved_rate': 'Approval Rate', 'date': 'Date'})
        fig2.update_yaxes(tickformat='.0%')
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning("⚠️ Model not loaded. Please ensure the API is running and the model is deployed.")

# Tab 4: About
with tab4:
    st.header("ℹ️ About This System")
    
    st.markdown("""
    ## 🏦 Loan Prediction System
    
    This is an MLOps-powered loan prediction system that uses machine learning to predict 
    whether a loan application will be approved or rejected.
    
    ### 🔄 Pipeline Components
    
    1. **Data Ingestion** - Load and validate raw data
    2. **Data Analysis** - Exploratory data analysis
    3. **Data Preprocessing** - Feature engineering and scaling
    4. **Model Training** - Train XGBoost, LightGBM, CatBoost models
    5. **Model Tuning** - Hyperparameter optimization with Optuna
    6. **Model Evaluation** - Comprehensive metrics and visualizations
    7. **Model Testing** - Test on unseen data
    8. **Drift Detection** - Monitor data drift with Evidently
    9. **Online Inference** - FastAPI for predictions
    
    ### 🧠 Models Used
    
    - **XGBoost** - Gradient boosting with regularization
    - **LightGBM** - Fast gradient boosting
    - **CatBoost** - Gradient boosting with categorical support
    
    ### 📊 Features Used for Prediction
    
    | Category | Features |
    |----------|----------|
    | Personal | Age, Occupation Status, Years Employed |
    | Financial | Annual Income, Savings & Assets, Current Debt |
    | Credit | Credit Score, Credit History Years, Defaults, Delinquencies |
    | Loan | Product Type, Loan Intent, Loan Amount, Interest Rate |
    | Ratios | Debt-to-Income, Loan-to-Income, Payment-to-Income |
    
    ### 🔧 API Endpoints
    
    | Endpoint | Method | Description |
    |----------|--------|-------------|
    | `/health` | GET | Health check |
    | `/predict` | POST | Single prediction |
    | `/predict/batch` | POST | Batch predictions |
    | `/predict/explain` | POST | Prediction with explanation |
    | `/model/info` | GET | Model information |
    
    ### 📝 Version
    
    - **Version**: 1.0.0
    - **Last Updated**: December 2025
    """)
    
    st.markdown("---")
    st.markdown("Built with ❤️ using Streamlit, FastAPI, and Machine Learning")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: gray;">
        <p>🏦 Loan Prediction System v1.0.0 | MLOps Project</p>
    </div>
    """,
    unsafe_allow_html=True
)
