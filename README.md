# 📊 Telecom Customer Churn Prediction

An end-to-end Machine Learning project that predicts whether a telecom customer is likely to churn, using customer demographic, billing, and contract information. The project covers **data preprocessing, model training, evaluation, and deployment readiness**.

---

## 🚀 Project Overview

Customer churn is a major challenge for telecom companies. This project builds a predictive system that helps identify customers who are likely to leave the service, enabling proactive retention strategies.

---

## 🧠 Problem Statement

To predict whether a customer will churn (`Yes / No`) based on historical customer data such as:

* Contract type
* Payment method
* Billing behavior
* Tenure and charges

---

## 📁 Dataset

* **Name:** Telco Customer Churn Dataset
* **Target Variable:** `Churn`

  * `1` → Customer will churn
  * `0` → Customer will not churn

---

## ⚙️ Tech Stack

* **Language:** Python
* **Libraries:**

  * pandas, numpy
  * scikit-learn
  * pickle
* **Models Used:**

  * Logistic Regression
  * Decision Tree Classifier
  * Random Forest Classifier

---

## 🛠️ Data Preprocessing Steps

1. Removed irrelevant column (`customerID`)
2. Selected only required features
3. Handled missing values
4. Converted categorical variables using `LabelEncoder`
5. Converted binary columns (`Yes/No`) into numeric values
6. Ensured all features are numeric for ML compatibility

---

## 📌 Selected Features

The final features used for training:

```
['tenure',
 'PaperlessBilling',
 'MonthlyCharges',
 'TotalCharges',
 'gender_numerical',
 'Contract_numerical',
 'Payment_method_numerical']
```

---

## 🤖 Model Training

Data was split into:

* **80% Training Data**
* **20% Testing Data**

Three models were trained and evaluated:

| Model               | Purpose              |
| ------------------- | -------------------- |
| Logistic Regression | Baseline model       |
| Decision Tree       | Rule-based model     |
| Random Forest       | Final selected model |

Random Forest provided the best overall performance and was chosen for deployment.

---

## 📈 Model Evaluation Metrics

Each model was evaluated using:

* Accuracy Score
* Confusion Matrix
* Classification Report (Precision, Recall, F1-score)

---

## 🎯 Churn Probability Output (Important)

In addition to churn prediction, the model also outputs **churn probability**, which indicates how confident the model is.

### Example:

* **Prediction:** Customer will churn
* **Churn Probability:** 82%

This is extremely useful for business decision-making.

---

## 💾 Saved Artifacts (for Deployment)

The following files are saved using `pickle`:

* `rf_model.pkl` → Trained Random Forest model
* `gender_label_encoder.pkl`
* `contract_label_encoder.pkl`
* `payment_label_encoder.pkl`

These ensure **consistent preprocessing during deployment**.

---

## 🌐 Deployment Ready

The project is designed to be deployed using:

* **Streamlit** 

The deployment interface allows users to:

* Enter customer details
* Get churn prediction
* View churn probability

---

## 🧾 requirements.txt

```
streamlit
pandas
numpy
scikit-learn
```

---

## 🧑‍💻 Author

**Prashant Jadhav**
Aspiring Data Analyst | Data Scientist | ML Engineer

---

## 📌 Key Takeaways

* Built a complete ML pipeline from scratch
* Focused on real-world deployment needs
* Ensured model explainability via probability output
* Industry-ready project suitable for portfolios and interviews

---

