# Fraud Detection System | سیستم تشخیص تراکنش‌های تقلبی

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-red.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0.0-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**A complete end-to-end machine learning pipeline for detecting fraudulent credit card transactions**

**یک پایپلاین کامل یادگیری ماشین برای تشخیص تراکنش‌های مالی تقلبی**

[English](#overview) | [فارسی](#معرفی)

</div>

---

## Table of Contents | فهرست مطالب

- [Overview](#overview) | [معرفی](#معرفی)
- [Features](#features) | [ویژگی‌ها](#ویژگیها)
- [Dataset](#dataset) | [دیتاست](#دیتاست)
- [Project Structure](#project-structure) | [ساختار پروژه](#ساختار-پروژه)
- [Installation](#installation) | [نصب و راه‌اندازی](#نصب-و-راهاندازی)
- [Usage](#usage) | [نحوه استفاده](#نحوه-استفاده)
- [Pipeline Workflow](#pipeline-workflow) | [گردش کار پایپلاین](#گردش-کار-پایپلاین)
- [Models](#models) | [مدل‌ها](#مدلها)
- [Results](#results) | [نتایج](#نتایج)
- [License](#license) | [مجوز](#مجوز)

---

## Overview

This project implements an **end-to-end machine learning pipeline** for detecting fraudulent credit card transactions. It addresses the critical challenge of **extreme class imbalance** (only 0.17% fraud) using SMOTE resampling and compares four state-of-the-art classification algorithms.

The pipeline is built with a **modular OOP architecture** — each phase (data loading, preprocessing, modeling, evaluation) is a standalone Python class, orchestrated through Jupyter notebooks.

### Key Highlights

- **Modular Architecture**: Clean separation of concerns with dedicated Python modules
- **4 Classification Algorithms**: Logistic Regression, Random Forest, XGBoost, LightGBM
- **Class Imbalance Handling**: SMOTE, Random Undersampling, and SMOTETomek
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, ROC Curves
- **Reproducible Pipeline**: 4 Jupyter notebooks with detailed documentation
- **Model Persistence**: Trained models saved via `joblib` (`.pkl`)
- **Results Visualization**: Confusion matrices, ROC curves, training times, and metric comparison charts

---

## Features

- **Automated Data Loading** — CSV ingestion with basic statistics and fraud distribution analysis
- **Feature Scaling** — `StandardScaler` applied to `Amount` and `Time` columns
- **Imbalance Correction** — 3 resampling strategies: SMOTE, RandomUnderSampler, SMOTETomek
- **Multi-Model Training** — Train and compare 4 different classifiers
- **Performance Visualization** — Confusion matrices, ROC curves, metric comparison bar charts
- **Model Persistence** — Save and load trained models using `joblib`
- **CSV Reporting** — Export model comparison results to CSV

---

## Dataset

This project uses the **[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)** dataset from Kaggle, containing transactions made by European cardholders in September 2013.

> ⚠️ **Note:** Due to the large file size, the dataset is **not uploaded** to this repository. You must download it manually from Kaggle.

### Dataset Characteristics

| Property | Value |
|----------|-------|
| Transactions | 284,807 |
| Features | 30 (`Time`, `V1`–`V28`, `Amount`) |
| Target | `Class` (0 = Normal, 1 = Fraud) |
| Normal Transactions | 284,315 (99.827%) |
| Fraud Transactions | 492 (0.173%) |
| Imbalance Ratio | 1:577 |
| Missing Values | None |

Features `V1`–`V28` are PCA-transformed for confidentiality. `Time` and `Amount` are the only non-transformed features.

### Download

```
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
```

After downloading, place `creditcard.csv` in the `data/` directory.

---

## Project Structure

```
fraud-detection/
│
├── data/
│   ├── creditcard.csv              # Raw dataset (download from Kaggle)
│   └── processed/                  # Preprocessed NumPy arrays
│       ├── x_train_resampled.npy
│       ├── y_train_resampled.npy
│       ├── x_test_scaled.npy
│       └── y_test.npy
│
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb      # Feature scaling & resampling
│   ├── 03_modeling.ipynb           # Model training & saving
│   └── 04_evaluation.ipynb         # Model evaluation & comparison
│
├── src/
│   ├── data_loader.py              # DataLoader class
│   ├── preprocessing.py            # Preprocessing class
│   ├── models.py                   # FraudDetectionModels class
│   └── evaluation.py               # ModelEvaluator class
│
├── results/
│   ├── models/                     # Trained model files (.pkl)
│   │   ├── logistic_regression.pkl
│   │   ├── random_forest.pkl
│   │   ├── xgboost.pkl
│   │   └── lightgbm.pkl
│   ├── plots/                      # Generated visualizations (.png)
│   │   ├── confusion_matrix_*.png
│   │   ├── roc_curves_comparison.png
│   │   ├── metrics_comparison.png
│   │   └── training_times.png
│   └── model_comparison.csv        # Performance comparison table
│
├── requirements.txt
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.8+
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/fraud-detection.git
   cd fraud-detection
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the dataset** from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the `data/` directory.

### Dependencies

```
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
imbalanced-learn==0.11.0
xgboost==1.7.6
lightgbm==4.0.0
matplotlib==3.7.2
seaborn==0.12.2
jupyter==1.0.0
```

---

## Usage

### Run Notebooks (Recommended)

Execute the notebooks in order:

```bash
jupyter notebook
```

| Step | Notebook | Description |
|------|----------|-------------|
| 1 | `01_eda.ipynb` | Exploratory Data Analysis — understand data distribution, correlations |
| 2 | `02_preprocessing.ipynb` | Feature scaling (StandardScaler) + SMOTE resampling |
| 3 | `03_modeling.ipynb` | Train all 4 models, save to `.pkl` files |
| 4 | `04_evaluation.ipynb` | Evaluate models, generate plots & comparison CSV |

### Programmatic Usage

```python
from src.data_loader import DataLoader
from src.preprocessing import Preprocessing
from src.models import FraudDetectionModels
from src.evaluation import ModelEvaluator

# 1. Load data
loader = DataLoader("data/creditcard.csv")
data = loader.load_data()
info = loader.get_basic_info()
x_train, x_test, y_train, y_test = loader.split_data()

# 2. Preprocess
prep = Preprocessing()
x_train_scaled, x_test_scaled = prep.scale_features(x_train, x_test)
x_resampled, y_resampled = prep.handle_imbalance(x_train_scaled, y_train, method='smote')

# 3. Train models
fm = FraudDetectionModels()
fm.initialize_models()
results = fm.train_all_models(x_resampled, y_resampled)

# 4. Evaluate
evaluator = ModelEvaluator()
for model_name, result in results.items():
    metrics, cm, y_pred, y_pred_proba = evaluator.evaluate_model(
        result['model'], x_test_scaled, y_test, model_name=model_name
    )
    print(f"{model_name}: {metrics}")
```

---

## Pipeline Workflow

```
┌─────────────────┐
│  Raw CSV Data   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Data Loading   │  ← DataLoader class
│  & Splitting    │     80/20 stratified split
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Feature Scaling │  ← Preprocessing class
│ (Amount, Time)  │     StandardScaler
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Class Imbalance │  ← SMOTE (default)
│    Handling     │     or Undersample / SMOTETomek
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Model Training  │  ← FraudDetectionModels class
│  (4 algorithms) │     Logistic Regression, Random Forest,
│                 │     XGBoost, LightGBM
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Evaluation    │  ← ModelEvaluator class
│  & Comparison   │     Metrics + Confusion Matrix + ROC
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Results & Plots │
└─────────────────┘
```

---

## Models

| Model | Type | Hyperparameters |
|-------|------|----------------|
| **Logistic Regression** | Linear classifier | `max_iter=1000`, `random_state=42` |
| **Random Forest** | Ensemble (bagging) | `n_estimators=100`, `max_depth=10`, `random_state=42` |
| **XGBoost** | Gradient boosting | `n_estimators=100`, `max_depth=6`, `learning_rate=0.1` |
| **LightGBM** | Gradient boosting (optimized) | `n_estimators=100`, `max_depth=6`, `learning_rate=0.1` |

### Evaluation Metrics

| Metric | Description | Why It Matters |
|--------|-------------|----------------|
| **Accuracy** | Overall correct predictions | General performance |
| **Precision** | TP / (TP + FP) | Minimize false alarms |
| **Recall** | TP / (TP + FN) | Catch all fraud cases |
| **F1-Score** | Harmonic mean of Precision & Recall | Best metric for imbalanced data |
| **ROC-AUC** | Area under the ROC curve | Model's discrimination ability |

---

## Results

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Random Forest** | 0.9978 | 0.4286 | 0.8878 | **0.5781** | **0.9894** |
| **LightGBM** | 0.9973 | 0.3783 | 0.8878 | 0.5305 | 0.9886 |
| **XGBoost** | 0.9971 | 0.3629 | 0.8776 | 0.5134 | 0.9877 |
| **Logistic Regression** | 0.9730 | 0.0560 | 0.9286 | 0.1057 | 0.9799 |

### Key Findings

- **Random Forest** achieves the best overall performance (F1-Score: 0.5781, ROC-AUC: 0.9894)
- **Logistic Regression** has the highest Recall (0.9286) but very low Precision (0.0560) — catches most frauds but with many false positives
- All tree-based models show strong discrimination ability (ROC-AUC > 0.98)
- The relatively low Precision across all models is expected given the extreme class imbalance (1:577) even after SMOTE

### Generated Artifacts

| Directory | Contents |
|-----------|----------|
| `results/models/` | 4 trained model files (`.pkl`) |
| `results/plots/` | Confusion matrices, ROC curves, metric comparison, training time charts |
| `results/model_comparison.csv` | Performance table in CSV format |

---

## License

This project is licensed under the MIT License.

---

<div align="center">

**⭐ If you find this project useful, please consider giving it a star! ⭐**

</div>
#   F r a u d - D e t e c t i o n  
 