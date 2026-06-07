# DecodeLabs Task 2 - Data Classification Using AI

**Name:** Celimpilo Mdluli
**Batch:** 2026

## Description
Iris flower classification using K-Nearest Neighbors (KNN) algorithm. The model learns patterns from data instead of following explicit rules.

## Features
- Loads Iris dataset (150 samples, 3 classes)
- Feature scaling using StandardScaler
- 80/20 train-test split
- KNN classifier with k=5
- Confusion matrix evaluation
- K-value tuning (3, 5, 7, 9, 11)

## Results
- Accuracy: 96.67%
- Setosa: 100% perfect classification
- Versicolor & Virginica: Minor overlap (expected in nature)

## How to Run
```bash
pip install scikit-learn numpy
python proj2.py
