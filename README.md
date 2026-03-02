# ✍️ Handwritten Digit Predicter (93.0% Accuracy)

**High-performance digit classification using an optimized Scikit-Learn Pipeline with PCA and XGBoost!**

[![Accuracy](https://img.shields.io)](https://scikit-learn.org)
[![Dataset](https://img.shields.io)](https://archive.ics.uci.edu)
[![Python](https://img.shields.io/badge/Python-3.13-orange)](https://www.python.org/)

## 📌 Results

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | **93.0%** |
| **Best Precision (Digit 1, 7)** | **1.00** |
| **Total Samples** | **1,797 (8x8 Grayscale)** |
| **Pipeline Components** | **StandardScaler -> PCA -> XGBoost** |
| **Dimensionality** | **64 Reduced to 10 Components** |

## 📁 Dataset
[SKLearn Load Digits (UCI ML Repository)](https://scikit-learn.org)  
**8x8 Handwritten Images** (Integers 0-16 representing pixel intensity).

## 🚀 The Pipeline Strategy
To achieve 93% accuracy, the model uses a three-stage pipeline:
1. **StandardScaler**: Normalizes pixel intensity for mathematical stability.
2. **PCA (n_components=10)**: Compresses the 64-pixel feature space into the 10 most important "eigen-digits," reducing noise and boosting XGBoost speed.
3. **XGBoost Classifier**: A Gradient Boosted Decision Tree ensemble that handles non-linear relationships between pixels better than simple linear models.

## 🛠️ Installation & Usage
```bash
pip install scikit-learn xgboost matplotlib joblib
python test.py
