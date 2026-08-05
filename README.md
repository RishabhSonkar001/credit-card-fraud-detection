# 💳 Credit Card Fraud Detection System

## 📌 Overview

This project is a Machine Learning-based Credit Card Fraud Detection System developed using Python and Streamlit.

It predicts whether a credit card transaction is **Fraud** or **Normal** using a trained Random Forest Classifier.

---
## Dataset

The dataset is not included in this repository because it exceeds GitHub's file size limit.

You can download it from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## 🚀 Features

- Upload CSV dataset
- Detect fraudulent transactions
- Prediction summary
- Fraud transaction filtering
- Download prediction report
- Interactive Streamlit interface

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

---

## 🤖 Machine Learning Model

- Algorithm: Random Forest Classifier
- Feature Scaling: StandardScaler
- Data Balancing: SMOTE
- Evaluation Metrics:
  - Precision
  - Recall
  - F1-Score
  - ROC-AUC

---

## 📂 Project Structure

```
Credit Card Fraud Detection/
│
├── app.py
├── model_training.ipynb
├── random_forest_model.pkl
├── creditcard.csv
├── requirements.txt
├── README.md
```

---

## ▶️ How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```

---

## 📊 Output

- Upload dataset
- Predict fraud transactions
- View prediction summary
- Download prediction report

---

## 👨‍💻 Author

Rishabh Sonkar