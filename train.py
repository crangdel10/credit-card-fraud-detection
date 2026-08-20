"""Credit card fraud detection: KNN (k=3,7), Naive Bayes, Logistic Regression, SVM.

Matches Report on Mini Project.pdf and the lab notebook (70/30 split).
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA_GZ = ROOT / "creditcard.csv.gz"
DATA_CSV = ROOT / "creditcard.csv"
DATA_DIR = ROOT / "data"
RELEASE = (
    "https://github.com/crangdel10/credit-card-fraud-detection/"
    "releases/download/kaggle-data"
)
PART_NAMES = [
    "creditcard.csv.gz.part00",
    "creditcard.csv.gz.part01",
    "creditcard.csv.gz.part02",
]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

sns.set_style("whitegrid")


def download_parts() -> list[Path]:
    DATA_DIR.mkdir(exist_ok=True)
    import urllib.request

    paths = []
    for name in PART_NAMES:
        dest = DATA_DIR / name
        if not dest.exists() or dest.stat().st_size == 0:
            url = f"{RELEASE}/{name}"
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, dest)
        paths.append(dest)
    return paths


def ensure_gzip() -> Path:
    if DATA_GZ.exists():
        return DATA_GZ
    parts = sorted(DATA_DIR.glob("creditcard.csv.gz.part*"))
    if len(parts) < 3:
        parts = download_parts()
    with DATA_GZ.open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())
    return DATA_GZ


def load_xy() -> tuple[pd.DataFrame, pd.Series]:
    if DATA_CSV.exists():
        df = pd.read_csv(DATA_CSV)
    else:
        try:
            df = pd.read_csv(ensure_gzip())
        except FileNotFoundError:
            raise SystemExit(
                "Missing dataset. Expected data/creditcard.csv.gz.part* "
                "or creditcard.csv.gz / creditcard.csv. See data/README.md."
            )
    print(df.head())
    print(df["Class"].value_counts())
    print("Nulls:", int(df.isna().sum().sum()), "duplicates:", int(df.duplicated().sum()))
    df = df.copy()
    df.drop(columns=["Time"], inplace=True)
    x = df.drop(columns=["Class"])
    y = df["Class"]
    return x, y


def plot_corr(x: pd.DataFrame, y: pd.Series) -> None:
    sample = x.assign(Class=y).sample(n=min(8000, len(x)), random_state=42)
    plt.figure(figsize=(10, 8))
    sns.heatmap(sample.corr(numeric_only=True), cmap="coolwarm", center=0)
    plt.title("Attribute correlations (8k sample)")
    plt.tight_layout()
    plt.savefig(RESULTS / "correlation.png", dpi=140)
    plt.close()


def evaluate(name: str, model, x_train, x_test, y_train, y_test, knn: bool) -> dict:
    print(f"\nTraining {name}")
    start = time.time()
    if knn:
        x_tr = np.ascontiguousarray(x_train.to_numpy(dtype=np.float64))
        x_te = np.ascontiguousarray(x_test.to_numpy(dtype=np.float64))
        model.fit(x_tr, y_train)
        y_pred = model.predict(x_te)
        y_score = model.predict_proba(x_te)[:, 1]
    else:
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(x_test)[:, 1]
        else:
            y_score = model.decision_function(x_test)
    elapsed = time.time() - start
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)
    print(classification_report(y_test, y_pred, digits=4))
    print(f"Accuracy: {acc:.4%} | Time: {elapsed:.2f}s")

    safe = name.replace(" ", "_").replace("=", "")
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(RESULTS / f"cm_{safe}.png", dpi=140)
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{name} - ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS / f"roc_{safe}.png", dpi=140)
    plt.close()
    return {"Model": name, "Accuracy": acc, "Train Time (s)": elapsed}


def main() -> None:
    x, y = load_xy()
    plot_corr(x, y)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    x_train = x_train.copy()
    x_test = x_test.copy()
    x_train["Amount"] = scaler.fit_transform(x_train[["Amount"]]).ravel()
    x_test["Amount"] = scaler.transform(x_test[["Amount"]]).ravel()
    # LinearSVC stands in for Weka SVM on the full set (RBF SVC is too slow on 200k rows).
    models = [
        ("KNN (k=3)", KNeighborsClassifier(n_neighbors=3), True),
        ("KNN (k=7)", KNeighborsClassifier(n_neighbors=7), True),
        ("Naive Bayes", GaussianNB(), False),
        ("Logistic Regression", LogisticRegression(max_iter=1000, solver="lbfgs"), False),
        ("SVM (linear)", LinearSVC(max_iter=4000, dual="auto"), False),
    ]
    rows = [
        evaluate(name, model, x_train, x_test, y_train, y_test, knn)
        for name, model, knn in models
    ]
    summary = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    print("\nSummary")
    print(summary)
    summary.to_csv(RESULTS / "model_accuracies.csv", index=False)


if __name__ == "__main__":
    main()
