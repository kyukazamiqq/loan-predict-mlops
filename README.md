# MLOps Loan Prediction Project

Complete MLOps pipeline for loan status prediction with data drift detection using Evidently.

## 📁 Project Structure

```
mlops_1/
├── config/
│   └── config.yaml              # Main configuration file
├── data/
│   ├── production_data.csv      # Raw data
│   └── processed/               # Processed data splits
├── app/
│   └── streamlit_app.py         # Interactive dashboard
├── src/
│   ├── data/
│   │   ├── ingestion.py         # Data loading and validation
│   │   ├── analysis.py          # Exploratory data analysis
│   │   └── preprocessing.py     # Data preprocessing
│   ├── models/
│   │   ├── trainer.py           # Model training
│   │   └── tuning.py            # Hyperparameter tuning
│   ├── evaluation/
│   │   ├── evaluator.py         # Model evaluation
│   │   ├── testing.py           # Model testing
│   │   └── drift_detection.py   # Data drift detection (Evidently)
│   ├── inference/
│   │   └── api.py               # FastAPI for online inference
│   ├── pipeline/
│   │   └── main_pipeline.py     # Main pipeline orchestrator
│   └── utils/
│       └── config.py            # Configuration utilities
├── artifacts/                   # Model artifacts and plots
│   ├── models/                  # Saved models
│   ├── plots/                   # Visualization plots
│   └── reports/                 # Analysis reports
├── logs/                        # Log files
├── mlruns/                      # MLflow tracking
├── Dockerfile                   # Docker configuration
├── docker-compose.yml           # Docker Compose configuration
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🔄 Data Flow Pipeline

1. **Data Ingestion** - Load and validate raw data
2. **Data Analysis** - Exploratory data analysis with visualizations
3. **Data Preprocessing** - Feature engineering, encoding, and scaling
4. **Model Training** - Train XGBoost, LightGBM, and CatBoost models
5. **Model Tuning** - Hyperparameter optimization with Optuna
6. **Model Evaluation** - Comprehensive metrics and visualizations
7. **Model Testing** - Test model on unseen data
8. **Drift Detection** - Monitor data drift with Evidently
9. **Online Inference** - Deploy model with FastAPI

## 🚀 Quick Start

### Using Docker (Recommended)

#### Default: API + Dashboard (Skip Training)
```bash
# Uses existing model artifacts - fast startup
docker-compose up

# Run in background
docker-compose up -d
```
- ✅ API: http://localhost:8000
- ✅ Dashboard: http://localhost:8501

#### Full Pipeline: Training + API + Dashboard
```bash
docker-compose --profile full up
```

#### Training Only
```bash
docker-compose --profile training up mlops-training
```

#### With MLflow UI
```bash
docker-compose --profile mlflow up
```
- ✅ MLflow: http://localhost:5000

#### Useful Docker Commands
```bash
# Stop all containers
docker-compose down

# Rebuild after code changes
docker-compose up --build

# View logs
docker-compose logs -f mlops-api
docker-compose logs -f streamlit-dashboard

# Restart a service
docker-compose restart mlops-api
```

### Local Development

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run full pipeline
python src/pipeline/main_pipeline.py --mode full

# Run training only (faster)
python src/pipeline/main_pipeline.py --mode training

# Skip tuning (faster)
python src/pipeline/main_pipeline.py --mode full --skip-tuning

# Run API server
uvicorn src.inference.api:app --host 0.0.0.0 --port 8000

# Run Dashboard (in new terminal)
streamlit run app/streamlit_app.py
```

## � Docker Services

| Service | Description | Port | Command |
|---------|-------------|------|---------|
| `mlops-api` | API only (default) | 8000 | `docker-compose up` |
| `mlops-full` | Training + API | 8000 | `docker-compose --profile full up` |
| `streamlit-dashboard` | Interactive UI | 8501 | (starts with api) |
| `mlops-training` | Training only | - | `docker-compose --profile training up mlops-training` |
| `mlflow-server` | MLflow UI | 5000 | `docker-compose --profile mlflow up` |

## �📊 API Endpoints

After starting the API server, access:

- **Swagger UI**: http://localhost:8000/docs
- **Health Check**: GET http://localhost:8000/health
- **Single Prediction**: POST http://localhost:8000/predict
- **Batch Prediction**: POST http://localhost:8000/predict/batch
- **Prediction with Explanation**: POST http://localhost:8000/predict/explain
- **Model Info**: GET http://localhost:8000/model/info
- **Reload Model**: GET http://localhost:8000/model/reload
- **Metrics**: GET http://localhost:8000/metrics

### Example API Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

## 🖥️ Interactive Dashboard

The project includes a Streamlit dashboard for interactive predictions.

### Dashboard Features

- **📝 Single Prediction**: Fill in applicant details to get loan prediction with probability gauge
- **📊 Batch Prediction**: Upload CSV file for bulk predictions with download results
- **📈 Analytics**: View model performance and monitoring metrics
- **ℹ️ About**: System documentation and API info

### Access Dashboard

- **Docker**: http://localhost:8501 (starts automatically with `docker-compose up`)
- **Local**: Run `streamlit run app/streamlit_app.py` or `run_dashboard.bat`

## 📈 Artifacts

Each pipeline run generates artifacts:

### Training Artifacts (`artifacts/training_<model>_<timestamp>/`)
- `<model>_model.joblib` - Trained model
- `plots/` - Training curves, confusion matrix, ROC curve, feature importance
- `metadata.yaml` - Training metadata

### Tuning Artifacts (`artifacts/tuning_<model>_<timestamp>/`)
- `<model>_tuned_model.joblib` - Tuned model
- `plots/` - Optimization history, parameter importance
- `trials_history.csv` - All trials from Optuna
- `metadata.yaml` - Tuning metadata

### Evaluation Artifacts (`artifacts/evaluation_<model>_<timestamp>/`)
- `plots/` - Detailed evaluation plots
- `evaluation_metrics.json` - All metrics
- `classification_report.txt` - Classification report

### Drift Detection Artifacts (`artifacts/detection_drift_<timestamp>/`)
- `reports/` - HTML reports from Evidently
- `drift_summary.json` - Drift detection summary

## 🔧 Configuration

Edit `config/config.yaml` to customize:

```yaml
project:
  name: "mlops_loan_prediction"
  
training:
  models:
    - name: "xgboost"
      enabled: true
    - name: "lightgbm"
      enabled: true
    - name: "catboost"
      enabled: true

tuning:
  n_trials: 50
  timeout: 3600
  cv_folds: 5
```

## 📉 Drift Detection with Evidently

The pipeline includes automatic data drift detection:

```python
from src.evaluation.drift_detection import DriftDetector

detector = DriftDetector()
results = detector.run(reference_data, current_data)
```

Generated reports:
- `data_drift_report.html` - Comprehensive data drift analysis
- `data_quality_report.html` - Data quality metrics
- `target_drift_report.html` - Target variable drift
- `drift_tests_report.html` - Statistical drift tests

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## 📝 Logging

Logs are saved to `logs/` directory with timestamps:
- `pipeline_<timestamp>.log` - Main pipeline logs

##  Models

The pipeline trains and compares:

- **XGBoost** - Gradient boosting with regularization
- **LightGBM** - Fast gradient boosting
- **CatBoost** - Gradient boosting with categorical support

Best model is automatically selected based on validation ROC-AUC.

## 🔍 Monitoring

- **MLflow**: Track experiments, parameters, and metrics (http://localhost:5000)
- **Evidently**: Monitor data drift in production
- **API Metrics**: `/metrics` endpoint for API health
- **Dashboard**: Real-time prediction analytics

## 📄 License

MIT License
