# Disease Prediction from Clinical Data (AIN3101 Course Project)

Machine Learning, Fall 2026, School of AI & Data Management, Badr University in Assiut.

**Team:** Saad Fakry, Riyad Mohamed, Eyad Mohamed

Binary classification (patient has the disease or not) on two open datasets, each with three different models:
Logistic Regression (linear), Random Forest (tree ensemble), SVM with RBF kernel (kernel method).

**Google Colab notebook (run in the browser, no setup):** https://colab.research.google.com/github/Aboleila-Engineer/ml-disease-prediction-ckd-ilpd/blob/main/ML_Project_Notebook.ipynb

**GitHub:** https://github.com/Aboleila-Engineer/ml-disease-prediction-ckd-ilpd

## Datasets (in `data/`)

| Dataset | Source | License | Rows |
|---|---|---|---|
| Chronic Kidney Disease | UCI ML Repository, dataset 336: https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease | CC BY 4.0 | 400 |
| Indian Liver Patient (ILPD) | UCI ML Repository, dataset 225: https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset | CC BY 4.0 | 583 |

## How to run

In Colab: open the link above, then Runtime > Run all. Locally:

```bash
pip install -r requirements.txt
python run_experiments.py        # trains, tunes, evaluates; writes results/ (tables, JSON, figures)
```

Run from the project folder. Expected run time: about 30 seconds.

## What the code does

1. Loads and cleans both datasets (whitespace fix in CKD text cells, missing values imputed).
2. Splits each dataset 80/20 with stratification (seed 42); the same split is used for all models.
3. Pipelines: imputation, scaling (not for Random Forest), one-hot encoding, model.
4. Tunes main hyper-parameters with 5-fold cross-validated grid search on the training set (ROC-AUC).
5. Evaluates on the test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves.
6. Saves all figures to `results/`.

## Files

- `ML_Project_Notebook.ipynb`: the Colab notebook (code).
- `run_experiments.py`: the same code as a script.
- The scientific report (PDF) is submitted separately; it contains the Colab link above.
- `data/`: the two datasets.

## Main results (test set)

See Tables 2 and 3 in the report. Short version: all models reach 97.5% to 100% accuracy on CKD; on ILPD Logistic Regression is best (ROC-AUC 0.83), Random Forest over-fits, and the SVM predicts "disease" for everyone.

These models are for study only and are not medical advice.
