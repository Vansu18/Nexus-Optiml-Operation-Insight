# NEXUS OptiML 2026 — Operation Insight

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-HistGradientBoosting-F7931E?logo=scikit-learn&logoColor=white)
![Result](https://img.shields.io/badge/Rank-Top%2021%20%2F%20100%2B-success)
![ROC-AUC](https://img.shields.io/badge/Private%20ROC--AUC-0.56757-informational)

Machine learning pipeline developed by **Team OptiTwins** for the **NEXUS OptiML 2026 — Operation Insight** competition. The goal is to predict the probability that an individual e-commerce order line will be returned, generalizing across future transactions in a noisy, multi-table environment.

---

## 🏆 Competition Results

* **Final Standing:** Top 21 out of 100+ teams
* **Private Leaderboard Score:** `0.56757` ROC-AUC
* **Evaluation Metric:** Area Under the Receiver Operating Characteristic Curve (ROC-AUC)

---

## 📊 Dataset Overview

The dataset models a realistic e-commerce ecosystem across **1,880,000 total order lines** spanning **5 interconnected relational tables**:

| Table | Description | Key Records / Attributes |
| :--- | :--- | :--- |
| **`train.csv`** | Historical order lines with return labels (Months 1–24) | 1,400,005 rows |
| **`test.csv`** | Future order lines for prediction (Months 25–30) | 479,995 rows |
| **`customers.csv`** | Customer demographics & account metadata | 204,930 records (region, tier, signup date, age band) |
| **`products.csv`** | Product catalog & physical specifications | 48,677 records (category, price, weight, dimensions, supplier) |
| **`stores.csv`** | Storefront & marketplace seller details | 454 records (channel, format, size, tenure, rating) |
| **`calendar.csv`** | Weekly macroeconomic & seasonal indicators | 132 records (holidays, CPI, fuel price, unemployment) |

---

## 🧠 Approach & Key Engineering Decisions

* **Out-of-Time Generalization:** Because the test set represents a future time window (Months 25–30), random k-fold splits cause severe data leakage. Validation was structured temporally to reflect real-world future forecasting.
* **Multi-Table Feature Engineering (`code/features.py`):**
  * Joined order lines with customer, product, store, and weekly calendar tables.
  * Handled real-world data imperfections (missing values, timestamp alignments, and inconsistent records).
  * Engineered domain-specific signals across pricing, discounts, freight ratios, physical dimensions/volume, customer/store tenure, and order-level basket context.
* **Modeling (`code/model_code.py` & `code/train.py`):**
  * Trained histogram-based gradient boosted decision trees (`HistGradientBoostingClassifier` via Scikit-Learn) optimized for large tabular datasets (1.4M+ rows).
  * Persisted trained model artifacts (`model_robust.joblib` and `model_v1.joblib`) with `joblib` for reproducible inference.

---

## 📁 Repository Structure

```text
Nexus-Optiml-Operation-Insight/
├── code/
│   ├── features.py          # Multi-table merging & feature engineering pipeline
│   ├── model_code.py        # Model architecture & validation logic
│   └── train.py             # End-to-end training script
├── model/
│   ├── model_robust.joblib  # Saved robust model artifact
│   └── model_v1.joblib      # Saved baseline/v1 model artifact
├── docs/
│   └── writeup.txt          # Detailed competition methodology writeup
├── .gitignore
├── README.md
└── requirements.txt
```

---

## ⚙️ Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/Vansu18/Nexus-Optiml-Operation-Insight.git
   cd Nexus-Optiml-Operation-Insight
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the training pipeline**
   Ensure the competition CSV files (`train.csv`, `test.csv`, `customers.csv`, `products.csv`, `stores.csv`, `calendar.csv`) are placed in your configured data directory, then run:
   ```bash
   python code/train.py
   ```

---

## 👥 Team OptiTwins

* **Vanshika Premal Shah** — [Vansu18](https://github.com/Vansu18)
* **Richa** — [Richa-techhub](https://github.com/Richa-techhub)

---

*Note: Raw competition CSV files and generated `submission.csv` predictions are excluded from this repository via `.gitignore`.*