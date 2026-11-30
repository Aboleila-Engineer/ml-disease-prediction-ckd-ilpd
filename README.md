# Disease Prediction: Chronic Kidney Disease and Indian Liver Patient (AIN3101)

Team: Saad Fakry, Riyad Mohamed, Eyad Mohamed

Google Colab notebook (Runtime > Run all): https://colab.research.google.com/github/Aboleila-Engineer/ml-disease-prediction-ckd-ilpd/blob/main/ML_Project_Notebook.ipynb

Binary classification (patient has the disease or not) on two datasets, each with three models:
Logistic Regression (Ridge L2 or Lasso L1 penalty chosen by cross-validation), Decision Tree, SVM (RBF). Same stratified 80/20 split for every model,
hyper-parameters tuned with 5-fold cross-validation on the training set, metrics: accuracy,
precision, recall, F1 and confusion matrix.

## Datasets (files `data/ckd.csv` and `data/ilpd.csv`)

| Dataset | File | Source | License |
|---|---|---|---|
| Chronic Kidney Disease (400 patients) | `data/ckd.csv` | https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease | CC BY 4.0 |
| Indian Liver Patient, ILPD (583 patients) | `data/ilpd.csv` | https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset | CC BY 4.0 |

## How to run

In Colab: open the link above and choose Runtime > Run all. Locally:

```
pip install -r requirements.txt
python run_experiments.py
```

Results and figures are saved in `results/`.

## Files

- `ML_Project_Notebook.ipynb`: the notebook
- `run_experiments.py`: the same code as a script
- `data/ckd.csv`, `data/ilpd.csv`: the two datasets
- `requirements.txt`: libraries
