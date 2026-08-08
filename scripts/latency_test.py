import time
import statistics
import requests

URL = "http://127.0.0.1:8000/predict"

payload = {
    "customerID": "TEST001",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
}

latencies = []

for i in range(30):
    start = time.perf_counter()

    response = requests.post(URL, json=payload)

    end = time.perf_counter()

    if response.status_code == 200:
        latencies.append((end - start) * 1000)
    else:
        print("Request failed:", response.status_code)

latencies.sort()

avg_latency = statistics.mean(latencies)
p95_index = int(len(latencies) * 0.95) - 1
p95_latency = latencies[p95_index]

print("==============================")
print("INFERENCE LATENCY TEST")
print("==============================")
print(f"Requests: {len(latencies)}")
print(f"Average latency: {avg_latency:.2f} ms")
print(f"P95 latency: {p95_latency:.2f} ms")
print(f"Min latency: {min(latencies):.2f} ms")
print(f"Max latency: {max(latencies):.2f} ms")