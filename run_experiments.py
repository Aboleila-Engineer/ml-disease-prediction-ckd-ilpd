"""End-to-end ML project (AIN3101): 3 methods x 2 datasets, disease-prediction classification.
Run:  python run_experiments.py   (data in ./data, outputs in ./results)
"""
import json, os, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (roc_curve, accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score)

SEED = 42
os.makedirs("results", exist_ok=True)

# ---------- 1. Load datasets ----------
def load_ckd():
    df = pd.read_csv("data/ckd.csv")
    # data cleaning: the raw file has stray tabs/spaces in text cells (e.g. 'ckd\t', '\tno')
    for c in df.select_dtypes(exclude="number").columns:
        df[c] = df[c].astype(object).where(df[c].isna(), df[c].astype(str).str.strip()).replace("?", np.nan)
    y = (df["class"] == "ckd").astype(int)          # 1 = chronic kidney disease
    return df.drop(columns="class"), y, "Chronic Kidney Disease", "disease"

def load_ilpd():
    df = pd.read_csv("data/ilpd.csv")
    y = (df["Selector"] == 1).astype(int)           # 1 = liver patient, 2 = not
    return df.drop(columns="Selector"), y, "Indian Liver Patient", "disease"

# ---------- 2. Preprocessing (fit on train only, inside the pipeline) ----------
def make_preprocessor(X, scale=True):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale: num_steps.append(("sc", StandardScaler()))
    parts = [("num", Pipeline(num_steps), num)]
    if cat:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat))
    return ColumnTransformer(parts)

# ---------- 3. Three different model families + hyper-parameter grids ----------
def models(X):
    return {
      "Logistic Regression": (Pipeline([("pre", make_preprocessor(X)),
                              ("m", LogisticRegression(max_iter=5000, random_state=SEED))]),
                              {"m__C": [0.01, 0.1, 1, 10, 100]}),
      "Random Forest": (Pipeline([("pre", make_preprocessor(X, scale=False)),
                              ("m", RandomForestClassifier(random_state=SEED, n_jobs=-1))]),
                              {"m__n_estimators": [100, 300], "m__max_depth": [None, 10, 20],
                               "m__min_samples_leaf": [1, 3]}),
      "SVM (RBF)": (Pipeline([("pre", make_preprocessor(X)),
                              ("m", SVC(kernel="rbf"))]),
                    {"m__C": [0.1, 1, 10, 100], "m__gamma": ["scale", 0.01, 0.001]}),
    }

results, summary_rows, confs, eda = [], [], {}, {}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
for loader in (load_ckd, load_ilpd):
    X, y, name, pos = loader()
    eda[name] = dict(rows=int(X.shape[0]), features=int(X.shape[1]),
                     categorical=int(X.select_dtypes(exclude="number").shape[1]),
                     missing=int(X.isna().sum().sum()), positive_rate=round(float(y.mean()), 4), majority_baseline=round(float(max(y.mean(),1-y.mean())), 4),
                     positive_label=pos)
    # --- EDA figures: class distribution + correlation heatmap ---
    k = len(eda) 
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    cnt = y.value_counts().sort_index(); ax.bar(["no disease", "disease"], cnt.values, color=["#4c9f70", "#c0504d"])
    for j, v in enumerate(cnt.values): ax.text(j, v, f"{v} ({100*v/len(y):.1f}%)", ha="center", va="bottom", fontsize=8)
    ax.set_title(f"Class distribution: {name}", fontsize=10); ax.set_ylabel("patients"); ax.set_ylim(0, cnt.max()*1.15)
    plt.tight_layout(); plt.savefig(f"results/fig_classdist_{k}.png", dpi=170); plt.close()
    num = X.select_dtypes(include="number").copy(); num["target"] = y.values
    cm_ = num.corr()
    fig, ax = plt.subplots(figsize=(7.5, 6.2)); im = ax.imshow(cm_, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cm_))); ax.set_yticks(range(len(cm_)))
    ax.set_xticklabels(cm_.columns, rotation=90, fontsize=7); ax.set_yticklabels(cm_.columns, fontsize=7)
    plt.colorbar(im, fraction=0.046); ax.set_title(f"Correlation heatmap (numeric features): {name}", fontsize=10)
    plt.tight_layout(); plt.savefig(f"results/fig_corr_{k}.png", dpi=170); plt.close()
    roc_store = {}
    # same stratified split for every method
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    for mname, (pipe, grid) in models(X).items():
        t = time.time()
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1, refit=True).fit(Xtr, ytr)
        fit_s = time.time() - t
        best = gs.best_estimator_
        pred = best.predict(Xte)
        r = dict(dataset=name, model=mname,
                 best_params={k.replace("m__", ""): v for k, v in gs.best_params_.items()},
                 cv_auc=round(gs.best_score_, 4),
                 train_acc=round(accuracy_score(ytr, best.predict(Xtr)), 4),
                 accuracy=round(accuracy_score(yte, pred), 4),
                 precision=round(precision_score(yte, pred), 4),
                 recall=round(recall_score(yte, pred), 4),
                 f1=round(f1_score(yte, pred), 4),
                 roc_auc=round(roc_auc_score(yte, best.decision_function(Xte) if hasattr(best,'decision_function') else best.predict_proba(Xte)[:,1]), 4),
                 tuning_seconds=round(fit_s, 1))
        sc_ = best.decision_function(Xte) if hasattr(best,'decision_function') else best.predict_proba(Xte)[:,1]
        roc_store[mname] = roc_curve(yte, sc_)[:2] + (r['roc_auc'],)
        results.append(r); confs[(name, mname)] = confusion_matrix(yte, pred)
        print(r, flush=True)

    fig, ax = plt.subplots(figsize=(4.8, 4))
    for m_, (fp, tp, a_) in roc_store.items(): ax.plot(fp, tp, label=f'{m_} (AUC={a_:.3f})')
    ax.plot([0,1],[0,1],'k--',lw=0.8,label='chance'); ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
    ax.set_title(f'ROC curves: {name}', fontsize=10); ax.legend(fontsize=7, loc='lower right')
    plt.tight_layout(); plt.savefig(f'results/fig_roc_{k}.png', dpi=170); plt.close()
df = pd.DataFrame(results)
df.to_csv("results/results.csv", index=False)
json.dump(dict(eda=eda, results=results), open("results/results.json", "w"), indent=1, default=str)

# ---------- 4. Figures ----------
metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
for i, name in enumerate(df.dataset.unique()):
    d = df[df.dataset == name].set_index("model")[metrics]
    ax = d.plot.bar(figsize=(7, 4), rot=0, ylim=(0, 1.3))
    ax.set_title(f"Test-set metrics: {name}"); ax.set_ylabel("score"); ax.legend(loc="upper center", ncol=5, fontsize=8)
    for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=7)
    plt.tight_layout(); plt.savefig(f"results/fig_metrics_{i+1}.png", dpi=170); plt.close()
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
    for a, m in zip(axs, d.index):
        ConfusionMatrixDisplay(confs[(name, m)], display_labels=["neg", "pos"]).plot(ax=a, colorbar=False, cmap="Blues")
        a.set_title(m, fontsize=9)
    fig.suptitle(f"Confusion matrices: {name}"); plt.tight_layout()
    plt.savefig(f"results/fig_confusion_{i+1}.png", dpi=170); plt.close()
    g = df[df.dataset == name].set_index("model")[["train_acc", "accuracy"]]
    ax = g.plot.bar(figsize=(6, 3.6), rot=0, ylim=(0.5, 1.2)); ax.set_title(f"Train vs test accuracy: {name}"); ax.legend(loc="upper center", ncol=2, fontsize=8)
    for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=7)
    plt.tight_layout(); plt.savefig(f"results/fig_overfit_{i+1}.png", dpi=170); plt.close()
print(df.to_string())
