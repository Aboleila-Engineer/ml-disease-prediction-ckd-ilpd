import os, json, urllib.request
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

SEED = 42
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
for f in ["ckd.csv", "ilpd.csv"]:
    if not os.path.exists("data/" + f):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/Aboleila-Engineer/ml-disease-prediction-ckd-ilpd/main/data/" + f, "data/" + f)

raw = {"Chronic Kidney Disease": pd.read_csv("data/ckd.csv"),
       "Indian Liver Patient": pd.read_csv("data/ilpd.csv")}
for name, df in raw.items():
    print(name, df.shape)

ckd = raw["Chronic Kidney Disease"]
for c in ckd.select_dtypes(exclude="number"):
    ckd[c] = ckd[c].where(ckd[c].isna(), ckd[c].astype(str).str.strip())

data = {
    "Chronic Kidney Disease": (ckd.drop(columns="class"), (ckd["class"] == "ckd").astype(int)),
    "Indian Liver Patient": (raw["Indian Liver Patient"].drop(columns="Selector"),
                             (raw["Indian Liver Patient"]["Selector"] == 1).astype(int)),
}

def preprocessor(X, scale):
    num = X.select_dtypes(include="number").columns
    cat = X.select_dtypes(exclude="number").columns
    num_steps = [("fill", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    parts = [("num", Pipeline(num_steps), num)]
    if len(cat):
        parts.append(("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat))
    return ColumnTransformer(parts)

for name, (X, y) in data.items():
    print(name, "missing cells:", int(X.isna().sum().sum()), "| disease share:", round(float(y.mean()), 3))

splits = {}
for name, (X, y) in data.items():
    splits[name] = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(name, "train:", len(splits[name][0]), "test:", len(splits[name][1]))

lr = {}
for name, (X_train, X_test, y_train, y_test) in splits.items():
    pipe = Pipeline([("prep", preprocessor(X_train, True)), ("model", LogisticRegression(solver="liblinear"))])
    grid = {"model__penalty": ["l1", "l2"], "model__C": [0.01, 0.1, 1, 10, 100]}
    search = GridSearchCV(pipe, grid, cv=5, scoring="balanced_accuracy").fit(X_train, y_train)
    lr[name] = search
    print(name, search.best_params_)

dt = {}
for name, (X_train, X_test, y_train, y_test) in splits.items():
    pipe = Pipeline([("prep", preprocessor(X_train, False)), ("model", DecisionTreeClassifier(random_state=SEED))])
    grid = {"model__max_depth": [2, 3, 5, 10, None], "model__min_samples_leaf": [1, 5, 10]}
    search = GridSearchCV(pipe, grid, cv=5, scoring="balanced_accuracy").fit(X_train, y_train)
    dt[name] = search
    print(name, search.best_params_)

svm = {}
for name, (X_train, X_test, y_train, y_test) in splits.items():
    pipe = Pipeline([("prep", preprocessor(X_train, True)), ("model", SVC())])
    grid = {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.01, 0.001]}
    search = GridSearchCV(pipe, grid, cv=5, scoring="balanced_accuracy").fit(X_train, y_train)
    svm[name] = search
    print(name, search.best_params_)

models = {"Logistic Regression": lr, "Decision Tree": dt, "SVM (RBF)": svm}
rows, matrices = [], {}
for name, (X_train, X_test, y_train, y_test) in splits.items():
    for model_name, searches in models.items():
        best = searches[name].best_estimator_
        pred = best.predict(X_test)
        rows.append(dict(dataset=name, model=model_name,
                         best_params=", ".join(f"{k.split('__')[1]}={v}" for k, v in searches[name].best_params_.items()),
                         train_acc=round(accuracy_score(y_train, best.predict(X_train)), 3),
                         accuracy=round(accuracy_score(y_test, pred), 3),
                         precision=round(precision_score(y_test, pred), 3),
                         recall=round(recall_score(y_test, pred), 3),
                         f1=round(f1_score(y_test, pred), 3)))
        matrices[(name, model_name)] = confusion_matrix(y_test, pred)

results = pd.DataFrame(rows)
results.to_csv("results/results.csv", index=False)
for key, m in matrices.items():
    print(key, m.tolist())
results


fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, name in zip(axes, splits):
    d = results[results.dataset == name].set_index("model")[["accuracy", "precision", "recall", "f1"]]
    d.plot.bar(ax=ax, rot=0, ylim=(0, 1.25))
    ax.set_title(name)
    ax.set_ylabel("score")
    ax.legend(ncol=4, loc="upper center", fontsize=8)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7)
plt.tight_layout()
plt.savefig("results/fig1_comparison.png", dpi=170)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, name in zip(axes, splits):
    best = results[results.dataset == name].set_index("model")["f1"].idxmax()
    ax.imshow(matrices[(name, best)], cmap="Blues")
    for (r, c), v in np.ndenumerate(matrices[(name, best)]):
        ax.text(c, r, v, ha="center", va="center", fontsize=14, color="white" if v > matrices[(name, best)].max() / 2 else "black")
    ax.set_xticks([0, 1], ["no disease", "disease"])
    ax.set_yticks([0, 1], ["no disease", "disease"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{name}\n{best}", fontsize=10)
plt.tight_layout()
plt.savefig("results/fig2_confusion.png", dpi=170)
plt.show()
print(results.to_string())
