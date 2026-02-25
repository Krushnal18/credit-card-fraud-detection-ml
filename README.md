# 💳 Credit Card Fraud Detection using Machine Learning

This project implements an end-to-end **Credit Card Fraud Detection System** using machine learning techniques.  
The goal is to accurately identify fraudulent transactions from highly imbalanced financial data while prioritizing **fraud recall** over misleading accuracy metrics.

---

## 📌 Problem Statement

Credit card fraud datasets are extremely imbalanced, with fraudulent transactions accounting for less than 1% of all data.  
Traditional accuracy-based models fail in such scenarios.

This project focuses on:
- Handling class imbalance
- Optimizing recall and ROC-AUC
- Deploying a real-time prediction system using Streamlit

---

## 🛠 Tools & Technologies

- Python  
- Pandas, NumPy  
- Scikit-learn  
- XGBoost  
- Imbalanced-learn (SMOTE)  
- Matplotlib  
- Streamlit  

---

## 📊 Dataset

- Source: Kaggle Credit Card Fraud Dataset  
- Total Features: 30  
  - 28 anonymized PCA features  
  - `Time` and `Amount`  
- Target Variable:  
  - `0` → Normal Transaction  
  - `1` → Fraudulent Transaction  

---

## ⚙️ Project Workflow

1. Loaded and explored the dataset  
2. Performed **stratified train-test split** to preserve class distribution  
3. Handled class imbalance using **SMOTE** (applied only on training data)  
4. Trained multiple models:
   - Logistic Regression  
   - Random Forest  
   - XGBoost  
5. Evaluated models using:
   - Confusion Matrix  
   - Recall  
   - F1-score  
   - ROC-AUC  
6. Selected the best-performing model  
7. Performed **threshold tuning** to improve fraud recall  
8. Deployed the model using **Streamlit** for real-time predictions  

---

## 📈 Evaluation Metrics

Accuracy is not suitable for fraud detection due to class imbalance.

Key metrics used:
- **Recall (Fraud Class)** – priority metric  
- **F1-score**  
- **ROC-AUC**  

Threshold tuning was applied to balance fraud detection and false positives.

---

## 🚀 Streamlit Web App Features

- Manual transaction input (30 features)
- Fraud probability display
- Adjustable decision threshold
- Real-time prediction
- Business-aware warning about false positives

Run the app locally:
```bash
streamlit run app.py