"""Quick test script for API"""
import requests
import json

API_URL = "http://localhost:8000"

# Test health
print("Testing health endpoint...")
try:
    r = requests.get(f"{API_URL}/health", timeout=5)
    print(f"Health Status: {r.status_code}")
    print(f"Response: {r.json()}")
except Exception as e:
    print(f"Health Error: {e}")

print("\n" + "="*50 + "\n")

# Test prediction
print("Testing predict endpoint...")
test_data = {
    "age": 35,
    "occupation_status": "Employed",
    "years_employed": 5.5,
    "annual_income": 55000,
    "credit_score": 680,
    "credit_history_years": 8.0,
    "savings_assets": 15000,
    "current_debt": 10000,
    "defaults_on_file": 0,
    "delinquencies_last_2yrs": 0,
    "derogatory_marks": 0,
    "product_type": "Personal Loan",
    "loan_intent": "Debt Consolidation",
    "loan_amount": 25000,
    "interest_rate": 12.5,
    "debt_to_income_ratio": 0.18,
    "loan_to_income_ratio": 0.45,
    "payment_to_income_ratio": 0.15
}

try:
    r = requests.post(f"{API_URL}/predict", json=test_data, timeout=10)
    print(f"Predict Status: {r.status_code}")
    print(f"Response: {json.dumps(r.json(), indent=2)}")
except Exception as e:
    print(f"Predict Error: {e}")

print("\n" + "="*50 + "\n")

# Test explain
print("Testing predict/explain endpoint...")
try:
    r = requests.post(f"{API_URL}/predict/explain", json=test_data, timeout=10)
    print(f"Explain Status: {r.status_code}")
    print(f"Response: {json.dumps(r.json(), indent=2)}")
except Exception as e:
    print(f"Explain Error: {e}")
