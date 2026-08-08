


Mini Production ML System — Telco Customer Churn
An end-to-end production-oriented machine learning system for predicting customer churn.

What this project demonstrates
Batch data ingestion

Exploratory data analysis (EDA)

Reusable feature engineering

Training/serving feature consistency

Baseline and candidate model evaluation

Model artifact saving

FastAPI online inference

Inference latency measurement

Data-quality checks

Feature drift detection

Retraining trigger logic

Automated tests

Architecture and production design documentation

Project structure
mini-ml-production-system/
├── README.md
├── api/
├── artifacts/
│   ├── eval/
│   └── logs/
├── configs/
├── data/
│   ├── incoming/
│   ├── processed/
│   └── raw/
├── docs/
│   ├── DESIGN.pdf
│   ├── DESIGN.md
│   ├── architecture_mlme.png
│   └── plots/
├── models/
├── notebooks/
│   └── eda.py
├── scripts/
├── src/
└── tests/
Problem
The system predicts whether a telecom customer is likely to churn. The target is the Churn field from the Telco Customer Churn dataset.

Model results
Metric	Logistic Regression	Random Forest
Accuracy	0.8006	0.8070
Precision	0.6587	0.6759
Recall	0.5160	0.5241
ROC-AUC	0.8446	0.8444
Random Forest was selected as the candidate/deployed model because it improved accuracy, precision and recall while maintaining comparable ROC-AUC.

Inference performance
A local test of 30 API requests produced:

Average latency: 41.11 ms

P95 latency: 52.18 ms

Minimum: 34.98 ms

Maximum: 76.73 ms

Monitoring
The project includes:

data-quality checks

missing/out-of-range checks

feature drift checks

latency monitoring

model-performance monitoring plan

retraining trigger logic

The simulated recent batch contained 1,408 rows. Relative mean differences were 0.99% for tenure, 0.60% for MonthlyCharges and 0.32% for TotalCharges, so no significant drift was detected.

Testing
The project test suite completed successfully:

4 passed
Running the project
Activate the environment:

source .venv/bin/activate
Run ingestion:

python src/ingestion.py
Run EDA:

python notebooks/eda.py
Train/evaluate the models:

python src/train.py
Start the API using the project's FastAPI entry point, then test /predict through the API documentation.

Run tests:

pytest
Run latency measurement:

python scripts/latency_test.py
Run monitoring/drift checks using the provided scripts.

Documentation
The detailed design document is available as docs/DESIGN.pdf and docs/DESIGN.md. The architecture diagram and EDA/model/drift plots are in docs/.

Limitations
This is a mini production ML system rather than a full enterprise deployment. The latency measurements are local, monitoring is lightweight, and retraining is represented by decision logic rather than a production scheduler.

Future work
Possible improvements include containerization, CI/CD, model registry integration, a feature store, automated scheduled retraining, richer drift detection, explainability and production dashboards.