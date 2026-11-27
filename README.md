# Thyroid Disease (Sick) Classification

This repository contains the machine learning models and experiments for the Thyroid Disease (Sick) classification task, completed as part of ML Assignment 2.

GitHub RepositoryLink 
--> https://github.com/thevinay03/2026CT05163_ML_Assignment2

## Project Overview
- **Dataset**: UCI Thyroid Disease – "sick" (3,711 unique instances after cleaning, 27 features).
- **Task**: Binary classification – predicting whether a patient is "sick" (minority class, ~6.2%) or "negative" (majority class, ~93.8%).
- **Goal**: Build and evaluate five standard classification models, handle severe class imbalance, implement robust preprocessing pipelines, and prevent data leakage.

## Evaluation Metrics Summary
Below are the final evaluation metrics on the test set (20% split, stratified):

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9690 | 0.9595 | 0.8485 | 0.6087 | 0.7089 | 0.7037 |
| Decision Tree | 0.9838 | 0.9646 | 0.8696 | 0.8696 | 0.8696 | 0.8610 |
| kNN | 0.9717 | 0.9050 | 0.8788 | 0.6304 | 0.7342 | 0.7308 |
| Naive Bayes | 0.2153 | 0.5879 | 0.0690 | 0.9348 | 0.1286 | 0.0672 |
| Random Forest (Ensemble) | 0.9825 | 0.9941 | 0.9231 | 0.7826 | 0.8471 | 0.8411 |

## Key Observations
- **The Accuracy Trap**: A baseline model predicting only the majority class achieves **93.81% accuracy**. Accuracy is therefore highly misleading. This is why F1-score and Matthew's Correlation Coefficient (MCC) are utilized as much stricter summaries.
- **Decision Tree**: By limiting the depth (`max_depth=8`) and setting `min_samples_leaf=5`, the Decision Tree model avoided overfitting and yielded the most balanced performance with an F1-score of **0.8696** and an MCC of **0.8610**.
- **Random Forest**: Obtained the best overall discriminative power with an **AUC of 0.9941** and the highest **Precision of 0.9231**.
- **Naive Bayes**: Struggled severely with an accuracy of **21.53%**, as the independence assumption is heavily violated by related measurement flags and physical values.
- **kNN**: Suffered from high dimensionality (51 features post-encoding), resulting in a low Recall of **0.6304**.

## Repository Structure
- `model/`: Contains saved model pipeline files (`.joblib` format).
- `figures/`: Visualizations including ROC curves, confusion matrices, and feature metrics.
- `results.csv`: The exported evaluation metrics table.
- `test_data.csv`: Hold-out test partition used for final model evaluation.
