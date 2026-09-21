\# Network Intrusion Detection System using Machine Learning and Explainable AI



\## 📌 Project Overview



This project presents a Network Intrusion Detection System (NIDS) that uses Machine Learning and Explainable AI to detect malicious network traffic.



The system performs:



\- Binary intrusion detection

\- Multiclass attack classification

\- Machine Learning model comparison

\- Explainable AI using SHAP and LIME

\- Cross-dataset validation using CIC-IDS2017



\## 🎯 Objectives



1\. Detect normal and malicious network traffic.

2\. Classify different types of network attacks.

3\. Compare multiple Machine Learning algorithms.

4\. Explain model predictions using SHAP and LIME.

5\. Evaluate model generalization on a different dataset.



\## 📊 Datasets



\### UNSW-NB15



UNSW-NB15 is the primary dataset used for model training and testing.



It contains normal traffic and multiple attack categories including:



\- Generic

\- Exploits

\- Fuzzers

\- DoS

\- Reconnaissance

\- Analysis

\- Backdoor

\- Shellcode

\- Worms



The training and testing datasets are not included in this repository because of their large size.



\### CIC-IDS2017



CIC-IDS2017 is used for cross-dataset validation.



The CIC-IDS2017 dataset contains benign traffic and multiple attack types including:



\- DDoS

\- PortScan

\- Bot

\- DoS

\- FTP-Patator

\- SSH-Patator

\- Web Attacks

\- Infiltration

\- Heartbleed



The raw CIC-IDS2017 dataset is not included in this repository.



\## 🤖 Machine Learning Models



The following models were implemented and evaluated:



\- Random Forest

\- XGBoost

\- Multi-Layer Perceptron (MLP)

\- Support Vector Machine (SVM)



\## 📈 Binary Classification Results



| Model | Accuracy | Precision | Recall | F1 Score |

|---|---:|---:|---:|---:|

| Random Forest | 89.25% | 85.10% | 97.57% | 90.91% |

| XGBoost | 87.66% | 82.48% | 98.52% | 89.79% |

| MLP | 86.37% | 81.59% | 97.18% | 88.71% |

| SVM | 81.32% | 74.79% | 99.67% | 85.46% |



\## 🔎 Multiclass Classification



The system also classifies network traffic into 10 classes:



\- Normal

\- Generic

\- Exploits

\- Fuzzers

\- DoS

\- Reconnaissance

\- Analysis

\- Backdoor

\- Shellcode

\- Worms



\### Multiclass Results



| Model | Accuracy | Precision | Recall | F1 Score |

|---|---:|---:|---:|---:|

| Original Random Forest | 69.14% | 85.79% | 69.14% | 74.17% |

| Improved Random Forest | 74.99% | 83.74% | 74.99% | 78.42% |



The improved Random Forest increased accuracy from 69.14% to 74.99%, an improvement of 5.85 percentage points.



\## 🧠 Explainable AI



Two Explainable AI techniques were implemented:



\### SHAP



SHAP was used to identify the contribution of features to Random Forest predictions.



A representative test sample was used for SHAP analysis because of the computational cost of explaining a large number of samples.



Output:



`reports/figures/shap\_summary.png`



\### LIME



LIME was used to explain an individual Random Forest prediction.



Outputs:



\- `reports/figures/lime\_explanation.png`

\- `reports/figures/lime\_explanation.html`



\## 🌐 Cross-Dataset Validation



A separate Random Forest model using common features between UNSW-NB15 and CIC-IDS2017 was implemented.



Overall results:



| Metric | Result |

|---|---:|

| Accuracy | 38.48% |

| Precision | 13.81% |

| Recall | 40.49% |

| F1 Score | 20.59% |



The results show that performance decreases when the model is evaluated on a different dataset. This highlights the challenge of cross-dataset generalization caused by differences in feature distributions, traffic characteristics, and dataset construction.



\## 📁 Project Structure



```text

nids-explainable-ml/

│

├── .gitignore

│

├── data/

│   ├── raw/

│   └── processed/

│

├── models/

│

├── reports/

│   └── figures/

│       ├── accuracy\_comparison.png

│       ├── precision\_comparison.png

│       ├── recall\_comparison.png

│       ├── f1\_comparison.png

│       ├── shap\_summary.png

│       ├── lime\_explanation.png

│       ├── multiclass\_confusion\_matrix.png

│       └── improved\_multiclass\_confusion\_matrix.png

│

└── src/

&#x20;   ├── data\_preprocessing.py

&#x20;   ├── prepare\_dataset.py

&#x20;   ├── encode\_dataset.py

&#x20;   ├── train\_random\_forest.py

&#x20;   ├── train\_xgboost.py

&#x20;   ├── train\_mlp.py

&#x20;   ├── train\_svm.py

&#x20;   ├── compare\_models.py

&#x20;   ├── prepare\_multiclass.py

&#x20;   ├── train\_multiclass\_rf.py

&#x20;   ├── improve\_multiclass\_rf.py

&#x20;   ├── multiclass\_evaluation.py

&#x20;   ├── multiclass\_performance.py

&#x20;   ├── explain\_shap.py

&#x20;   ├── explain\_lime.py

&#x20;   ├── cross\_dataset\_validation.py

&#x20;   ├── final\_results\_summary.py

&#x20;   └── final\_multiclass\_summary.py

