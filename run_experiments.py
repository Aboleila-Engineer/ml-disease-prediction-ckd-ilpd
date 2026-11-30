import numpy as np, pandas as pd, os, json
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

SEED = 42
os.makedirs("results", exist_ok=True)

def load_ckd():
    df = pd.read_csv("data/ckd.csv")
    for c in df.select_dtypes(exclude="number"):
        df[c] = df[c].where(df[c].isna(), df[c].astype(str).str.strip())
    y = (df["class"] == "ckd").astype(int)
    return df.drop(columns="class"), y

def load_ilpd():
    df = pd.read_csv("data/ilpd.csv")
    y = (df["Selector"] == 1).astype(int)
    return df.drop(columns="Selector"), y

datasets = {"Chronic Kidney Disease": load_ckd(), "Indian Liver Patient": load_ilpd()}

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

def get_models(X):
    return {
        "Logistic Regression": (Pipeline([("prep", preprocessor(X, True)),
                                          ("model", LogisticRegression(max_iter=5000))]),
                                {"model__C": [0.01, 0.1, 1, 10, 100]}),
        "Random Forest": (Pipeline([("prep", preprocessor(X, False)),
                                    ("model", RandomForestClassifier(random_state=SEED))]),
                          {"model__n_estimators": [100, 300], "model__max_depth": [None, 10],
                           "model__min_samples_leaf": [1, 3]}),
        "SVM (RBF)": (Pipeline([("prep", preprocessor(X, True)), ("model", SVC())]),
                      {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.01, 0.001]}),
    }

rows, matrices, info = [], {}, {}
for name, (X, y) in datasets.items():

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    info[name] = dict(rows=len(X), features=X.shape[1], missing=int(X.isna().sum().sum()),
                      disease_share=round(float(y.mean()), 3), train=len(X_train), test=len(X_test))
    for model_name, (pipe, grid) in get_models(X).items():
        search = GridSearchCV(pipe, grid, cv=5, scoring="balanced_accuracy").fit(X_train, y_train)
        best = search.best_estimator_
        pred = best.predict(X_test)
        rows.append(dict(dataset=name, model=model_name,
                         best_params=", ".join(f"{k.split('__')[1]}={v}" for k, v in search.best_params_.items()),
                         train_acc=round(accuracy_score(y_train, best.predict(X_train)), 3),
                         accuracy=round(accuracy_score(y_test, pred), 3),
                         precision=round(precision_score(y_test, pred), 3),
                         recall=round(recall_score(y_test, pred), 3),
                         f1=round(f1_score(y_test, pred), 3)))
        matrices[(name, model_name)] = confusion_matrix(y_test, pred)

results = pd.DataFrame(rows)
results.to_csv("results/results.csv", index=False)
json.dump(dict(info=info, rows=rows, matrices={f"{k[0]}|{k[1]}": v.tolist() for k, v in matrices.items()}),
          open("results/results.json", "w"), indent=1)
print(results.to_string())

for i, name in enumerate(datasets, 1):
    d = results[results.dataset == name].set_index("model")[["accuracy", "precision", "recall", "f1"]]
    ax = d.plot.bar(figsize=(7, 4), rot=0, ylim=(0, 1.25))
    ax.set_title(f"Model comparison: {name}"); ax.set_ylabel("score"); ax.legend(ncol=4, loc="upper center")
    for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=7)
    plt.tight_layout(); plt.savefig(f"results/fig_bars_{i}.png", dpi=170); plt.show()

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, m in zip(axes, d.index):
        ax.imshow(matrices[(name, m)], cmap="Blues")
        for (r, c), v in np.ndenumerate(matrices[(name, m)]):
            ax.text(c, r, v, ha="center", va="center", fontsize=12, color="red")
        ax.set_xticks([0, 1], ["no disease", "disease"]); ax.set_yticks([0, 1], ["no disease", "disease"])
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(m, fontsize=10)
    fig.suptitle(f"Confusion matrices: {name}"); plt.tight_layout()
    plt.savefig(f"results/fig_conf_{i}.png", dpi=170); plt.show()
