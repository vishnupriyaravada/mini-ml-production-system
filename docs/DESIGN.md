Mini Production ML System — Telco Customer Churn Prediction
1. Problem Definition and Use Case

This project implements a production-oriented machine learning system for binary customer churn prediction using the Telco Customer Churn dataset. The objective is to predict whether a customer is likely to leave the telecommunications service.

The system is intended to support customer-retention teams. A prediction can be generated when a customer is being reviewed so that higher-risk customers can be prioritized for retention actions.

The model receives customer attributes such as tenure, contract type, monthly charges, services subscribed to, payment method, and demographic information. The output is a churn prediction together with a model version.

The system uses an online request-response inference pattern through a FastAPI service. This is appropriate because a retention application may request a prediction while a user is interacting with the system. Low response latency is therefore desirable.

The project focuses on production ML practices rather than state-of-the-art predictive performance. The main goals are reproducibility, consistent feature processing, model evaluation, serving, monitoring, and retraining strategy.

2. Data and Exploratory Data Analysis

The project uses the publicly available Telco Customer Churn dataset, containing customer-level telecommunications information and a binary Churn target.

The dataset contains 7,043 customer records and includes variables such as:

tenure
MonthlyCharges
TotalCharges
Contract
PaymentMethod
InternetService
OnlineSecurity
TechSupport
StreamingTV
StreamingMovies
SeniorCitizen
Partner
Dependents

The target variable is Churn, representing whether the customer left the service.

Before modelling, the data was inspected for missing values and inconsistent types. TotalCharges was converted from text to numeric values. Invalid values were handled during cleaning. The final analytical dataset contained no missing values.

Exploratory Data Analysis

EDA was performed to understand the distribution of churn and identify potentially useful relationships between customer characteristics and churn.

The repository contains five EDA plots:

churn_distribution.png
contract_churn.png
tenure_churn.png
monthly_charges.png
payment_method_churn.png

The churn distribution shows that the dataset contains both churned and non-churned customers, with the non-churn class being larger. This makes accuracy alone insufficient as a complete evaluation measure.

The contract analysis shows differences in churn behaviour between contract types. This motivated the creation of a month_to_month_contract feature.

Tenure was also investigated because customers with different lengths of service can have different churn behaviour. This motivated the tenure_bucket feature.

Monthly charges were examined because customers with different charge levels may have different churn risk. Payment method was also analysed because payment behaviour can contain useful predictive information.

The EDA therefore helped guide the feature engineering process rather than being performed only as a visual exercise.

3. Feature Engineering

Feature engineering was implemented in a shared feature-processing module. This allows the same transformation logic to be reused during training and inference, reducing the risk of training-serving skew.

The system creates more than five non-trivial features, including:

avg_monthly_spend — an estimated average monthly spending measure derived from total charges and tenure.
service_count — number of subscribed services.
monthly_vs_average_ratio — relationship between current monthly charges and average spending.
tenure_bucket — categorical grouping of customers based on tenure.
month_to_month_contract — binary encoding of whether the customer has a month-to-month contract.
electronic_payment — binary encoding of electronic payment usage.
senior_citizen — normalized representation of senior-citizen status.
household_support — feature derived from household characteristics such as partner/dependent information.

Additional categorical variables are encoded before being passed to the models.

Offline and Online Features

During training, features are generated from historical customer records. During inference, the API receives the corresponding raw customer attributes and uses the same feature-processing implementation.

This design avoids maintaining separate feature-engineering logic for training and serving.

Training-Serving Skew

Training-serving skew can occur if training features are calculated differently from production features. For example, a feature could use one definition during training and another definition during API inference.

To reduce this risk, feature transformations are implemented in a shared Python module. The training pipeline imports the same feature function used by inference. This creates a single source of truth for feature definitions.

A larger production implementation could use a centralized feature store or versioned feature pipelines, but the shared module is appropriate for this mini production system.

4. Data Ingestion Pipeline

A batch ingestion script is provided in the project.

The ingestion process reads the incoming Telco CSV data, performs basic preparation, and saves the processed data to:

data/processed/telco_churn_processed.csv

The ingestion script logs information about the operation. The implemented run processed:

7,043 rows read and 7,043 rows saved.

In a production environment, the same process could run daily or as a micro-batch job. Each new batch would be validated before being appended to a historical training-data table.

Data-quality checks should reject or quarantine files with missing required columns, unexpected data types, or excessive missing values.

5. Model Training and Offline Evaluation

The training pipeline follows a repeatable sequence:

Load data
→ Generate features
→ Split data
→ Train models
→ Evaluate models
→ Select candidate
→ Save model
→ Save evaluation report

Two models were evaluated.

Baseline — Logistic Regression

Logistic Regression was selected as the baseline because it is simple, fast, interpretable, and appropriate for binary classification.

Results:

Metric	Logistic Regression
Accuracy	0.8006
Precision	0.6587
Recall	0.5160
ROC-AUC	0.8446
Candidate — Random Forest

Random Forest was selected as the candidate because it can capture non-linear relationships between customer attributes without requiring extensive assumptions about the relationship between features and churn.

Results:

Metric	Random Forest
Accuracy	0.8070
Precision	0.6759
Recall	0.5241
ROC-AUC	0.8444

The Random Forest improved accuracy, precision, and recall compared with the baseline while maintaining a very similar ROC-AUC.

The candidate was therefore selected as the deployed model. The small difference in ROC-AUC should be acknowledged: the candidate's ROC-AUC is slightly below the baseline, so the promotion decision is based on the overall metric trade-off rather than claiming that the candidate is superior on every metric.

Metrics

Accuracy measures overall classification correctness.

Precision is important because retention interventions may have a cost, so the system should avoid unnecessarily targeting too many customers who are unlikely to churn.

Recall measures the proportion of actual churners identified by the system. This is particularly important because missing a high-risk customer can result in a lost retention opportunity.

ROC-AUC measures the model's ability to rank churners above non-churners across classification thresholds.

The evaluation report is saved under:

artifacts/eval/evaluation_report.json

The trained model is saved under:

models/churn_model.joblib
6. Model Serving and Inference Pattern

The trained model is exposed through a FastAPI service.

The primary endpoint is:

POST /predict

The endpoint accepts customer information as JSON and returns a prediction together with the model version.

The online inference approach was selected because a customer-retention application may need a prediction during an interactive workflow. The user should not have to wait for a large batch process to complete.

The system is designed for relatively low-latency predictions. The model is loaded once by the API rather than being retrained or loaded for every request.

The response includes model-version information to improve traceability. In a larger production system, model versions would also be associated with deployment metadata and a model registry.

7. Inference Performance

A latency test was implemented to send multiple prediction requests to the API.

The measured results were:

Measurement	Result
Requests	30
Average latency	41.11 ms
P95 latency	52.18 ms
Minimum latency	34.98 ms
Maximum latency	76.73 ms

The average latency of approximately 41 ms and P95 latency of approximately 52 ms indicate that the model can provide predictions quickly enough for an interactive application at this project scale.

These measurements are local development measurements rather than production-scale benchmarks. Network latency, concurrent traffic, hardware, containerization, and cloud infrastructure would affect real-world performance.

8. Monitoring and Data Quality

The monitoring design covers three categories.

Infrastructure Monitoring

The API should monitor:

Average latency
P95 latency
Request count
Error rate
API availability

A high P95 latency alert would indicate that users may be experiencing slow predictions. A sudden increase in errors could indicate an API, dependency, or model-loading problem.

Data and Feature Monitoring

The system performs lightweight data-quality checks, including checks for unexpected or invalid values.

The project also performs a simple drift comparison between the training data and a simulated recent batch.

The recent batch contained 1,408 rows.

Observed differences were:

Feature	Relative Mean Difference
Tenure	0.99%
MonthlyCharges	0.60%
TotalCharges	0.32%

The check reported:

OK: No significant mean drift detected.

These checks are intentionally simple. A production implementation could use more robust statistical drift measures and monitor categorical distributions as well.

Model and Business Monitoring

Once labelled outcomes become available, the system should monitor:

Accuracy
Precision
Recall
ROC-AUC
Churn-risk calibration
Retention conversion rate

Business stakeholders should receive alerts for meaningful model degradation or changes in the usefulness of churn predictions.

9. Retraining Strategy

The project includes retraining decision logic rather than a production scheduler.

The current evaluation produced:

Retrain: False
Reason: no retraining condition met

Possible retraining triggers are:

IF sufficient new training data is available
    OR recent ROC-AUC falls below the acceptable threshold
    OR significant feature drift is detected
THEN
    retrain and evaluate the new candidate

A practical production policy could trigger retraining when:

A defined amount of new labelled data becomes available.
ROC-AUC on recent labelled feedback decreases by a predefined amount.
Feature drift exceeds an agreed threshold.

A new model should not automatically replace the current production model. It should first pass the same offline evaluation and promotion guardrails.

10. Incident Scenario

One potential incident is an upstream schema change.

For example, the data provider could rename MonthlyCharges or change its data type from numeric to text.

The ingestion and data-quality checks should detect the schema problem before the data reaches model training or inference. The affected batch should be rejected or quarantined and an alert sent to the data/ML engineering team.

The production model should continue using the last known-good model rather than being replaced with a model trained on invalid data.

After the upstream issue is fixed, the batch can be reprocessed and the model can be retrained if necessary.

Another possible incident is model degradation caused by changing customer behaviour. This would be detected through recent labelled performance and drift monitoring, triggering investigation and potentially retraining.

11. Key Trade-offs and Limitations

The project deliberately uses relatively simple technologies so that the complete ML lifecycle can be demonstrated.

Logistic Regression provides a strong, interpretable baseline, while Random Forest provides greater ability to model non-linear relationships. The trade-off is that Random Forest is less directly interpretable and can require more computational resources.

The current feature-processing approach uses a shared Python module. This is effective for a small project but would not provide the scalability or governance of a dedicated feature store.

The monitoring implementation is also intentionally lightweight. Production systems would typically use centralized metrics, dashboards, alerting infrastructure, data-quality platforms, and model monitoring systems.

The latency measurements were performed locally with only 30 requests, so they should not be interpreted as a production capacity benchmark.

Finally, the dataset is historical and may not represent current customer behaviour. Model performance could therefore change after deployment.

12. Future Work

Several improvements could be made in a larger production implementation:

Deploy the API in a containerized environment.
Add CI/CD for automated testing and deployment.
Introduce a model registry with model versioning and approval workflows.
Use a centralized feature store for online/offline feature consistency.
Add automated scheduled ingestion and retraining.
Monitor feature distributions using more sophisticated drift metrics.
Add automated model rollback.
Perform threshold optimization based on the actual cost of false positives and false negatives.
Add explainability so retention teams can understand why a customer was classified as high risk.
Introduce dashboards for infrastructure, data quality, and model performance.
13. Architecture

The overall architecture is represented in the accompanying architecture diagram:

Data Source
    ↓
Batch Ingestion
    ↓
Processed Data
    ↓
Feature Engineering
    ↓
Training Pipeline
    ↓
Model Evaluation
    ↓
Saved Model
    ↓
FastAPI Serving
    ↓
Prediction Request

Monitoring runs across the ingestion, feature, model, and serving components. Drift and model-performance signals can trigger investigation or retraining.

The architecture diagram is provided separately as:

docs/architecture_mlme.png
14. Conclusion

This project demonstrates an end-to-end mini production ML system for customer churn prediction. It includes data ingestion, exploratory analysis, reusable feature engineering, baseline and candidate model evaluation, artifact storage, FastAPI serving, latency testing, automated tests, data-quality checks, drift detection, and retraining logic.

The system achieves a practical balance between simplicity and production awareness. While it is not a full enterprise ML platform, the architecture demonstrates the key principles required to move from an offline machine learning experiment toward a reproducible and monitorable production service.