# NIDS — Explainable Machine Learning Dashboard

## 1. Project Overview

This dashboard is part of an academic Network Intrusion Detection System (NIDS) project. It uses a trained Random Forest classifier and the UNSW-NB15 test dataset to demonstrate network traffic classification.

The dashboard is designed for local research and demonstration.

## 2. Dashboard Features

* **Overview:** Total test records, normal traffic, attack traffic and dataset charts.
* **Intrusion Detection:** Predict whether a selected saved dataset record is Normal or Attack.
* **Model Performance:** Calculate accuracy, precision, recall, F1-score and confusion matrix using ground-truth test labels.
* **Explainable AI:** Display global feature importance from the Random Forest model.
* **Traffic Analytics:** Browse and search saved test dataset records.
* **Prediction History:** Store recent predictions locally in the browser.

## 3. Technology Stack

* Python
* Flask
* Pandas and NumPy
* Scikit-learn
* HTML, CSS and JavaScript
* Chart.js

## 4. Folder Structure

```text
nids project/
├── backend/
├── data/
│   └── processed/
│       ├── X_test.csv
│       ├── y_test.csv
│       └── testing_clean.csv
├── models/
│   └── random_forest.pkl
└── dashboard/
    ├── server.py
    ├── index.html
    ├── style.css
    ├── app.js
    └── README.md
```

## 5. Requirements

The dashboard uses the existing project model and processed dataset files.

Install the required Python packages if they are missing:

```powershell
python -m pip install flask pandas numpy scikit-learn joblib
```

Chart.js is loaded from a CDN, so an internet connection may be required for charts.

## 6. How to Run

Open PowerShell in the project root directory:

```powershell
cd "C:\Users\Gonam kailash\OneDrive\Desktop\nids project"
```

Start the dashboard:

```powershell
python dashboard\server.py
```

Open this address in your browser:

```text
http://127.0.0.1:8000
```

Keep the terminal running while using the dashboard.

Press `Ctrl + C` in the terminal to stop the dashboard server.

## 7. API Endpoints

| Endpoint              | Purpose                               |
| --------------------- | ------------------------------------- |
| `GET /api/health`     | Check server and dataset loading      |
| `GET /api/model-info` | View model and feature information    |
| `GET /api/overview`   | Get dataset statistics                |
| `GET /api/metrics`    | Calculate test-set evaluation metrics |
| `GET /api/traffic`    | Search and paginate dataset records   |
| `POST /api/predict`   | Predict a saved test dataset row      |
| `GET /api/explain`    | Retrieve global feature importance    |

## 8. Evaluation Notes

Metrics are calculated by comparing predictions from the loaded Random Forest model with the labels in `y_test.csv`.

These results should be interpreted in the context of the dataset split and preprocessing pipeline. Duplicate records and possible train-test overlap should be investigated before making claims about generalisation to unseen traffic.

## 9. Explainability Notes

The current explanation endpoint reports global Random Forest feature importance. It does not claim to provide SHAP explanations for individual predictions.

## 10. Limitations

* The dashboard uses saved dataset records, not live network packet capture.
* Prediction history is stored in the current browser only.
* The model's confidence score is not a guarantee that a prediction is correct.
* The dashboard does not automatically block attacks or modify network traffic.
* Results depend on the trained model, preprocessing pipeline and supplied datasets.

## 11. Academic Use

This dashboard is intended for educational demonstration and research. Model metrics, explainability outputs and dataset limitations should be reported accurately in project documentation and presentations.
