"""Debug preprocessor type"""
import joblib
from pathlib import Path

# Find latest preprocessor
preprocessor_dirs = list(Path('artifacts').glob('preprocessing_*'))
print(f"Found {len(preprocessor_dirs)} preprocessor directories")

if preprocessor_dirs:
    latest = sorted(preprocessor_dirs)[-1]
    print(f"Latest: {latest}")
    
    preprocessor_path = latest / 'preprocessor.joblib'
    print(f"Loading from: {preprocessor_path}")
    
    preprocessor = joblib.load(preprocessor_path)
    print(f"Preprocessor type: {type(preprocessor)}")
    print(f"Preprocessor class name: {type(preprocessor).__name__}")
    
    # Check what transform returns
    import pandas as pd
    test_df = pd.DataFrame({
        'age': [35],
        'occupation_status': ['Employed'],
        'years_employed': [5.5],
        'annual_income': [55000],
        'credit_score': [680],
        'credit_history_years': [8.0],
        'savings_assets': [15000],
        'current_debt': [10000],
        'defaults_on_file': [0],
        'delinquencies_last_2yrs': [0],
        'derogatory_marks': [0],
        'product_type': ['Personal Loan'],
        'loan_intent': ['Debt Consolidation'],
        'loan_amount': [25000],
        'interest_rate': [12.5],
        'debt_to_income_ratio': [0.18],
        'loan_to_income_ratio': [0.45],
        'payment_to_income_ratio': [0.15]
    })
    
    print(f"\nTest DataFrame shape: {test_df.shape}")
    
    result = preprocessor.transform(test_df)
    print(f"Transform result type: {type(result)}")
    print(f"Transform result shape: {result.shape if hasattr(result, 'shape') else 'N/A'}")
