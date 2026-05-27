"""Train, cross-validate, and evaluate churn models; save metrics and plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split

from churn.data import TARGET, generate_churn_data
from churn.pipeline import build_pipeline

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def evaluate(model: str = "gradient_boosting") -> dict:
    df = generate_churn_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    pipe = build_pipeline(model)

    # 5-fold cross-validated ROC-AUC on the training split.
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc")

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    metrics = {
        "model": model,
        "n_samples": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_auc.std()), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "classification_report": classification_report(
            y_test, preds, output_dict=True, zero_division=0
        ),
    }
    return {"metrics": metrics, "pipe": pipe, "X_test": X_test, "y_test": y_test, "proba": proba}


def _save_roc(y_test, proba, auc: float) -> None:
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color="#0070F3", lw=2.5, label=f"ROC (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Churn model — ROC curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(REPORTS / "roc_curve.png", dpi=150)
    plt.close()


def _save_importance(pipe, X_test, y_test) -> list[dict]:
    result = permutation_importance(
        pipe, X_test, y_test, n_repeats=10, random_state=42, scoring="roc_auc"
    )
    order = np.argsort(result.importances_mean)[::-1]
    feats = [
        {"feature": X_test.columns[i], "importance": round(float(result.importances_mean[i]), 4)}
        for i in order
    ]

    top = feats[:8][::-1]
    plt.figure(figsize=(8, 5))
    plt.barh([f["feature"] for f in top], [f["importance"] for f in top], color="#0070F3")
    plt.xlabel("Drop in ROC-AUC when shuffled")
    plt.title("Permutation feature importance")
    plt.tight_layout()
    plt.savefig(REPORTS / "feature_importance.png", dpi=150)
    plt.close()
    return feats


def main() -> None:
    REPORTS.mkdir(exist_ok=True)

    results = {}
    runs = {}
    for model in ("logistic", "gradient_boosting"):
        out = evaluate(model)
        runs[model] = out
        results[model] = out["metrics"]
        print(
            f"{model:18s} CV AUC {out['metrics']['cv_roc_auc_mean']:.3f} "
            f"± {out['metrics']['cv_roc_auc_std']:.3f} | "
            f"test AUC {out['metrics']['test_roc_auc']:.3f} | "
            f"PR-AUC {out['metrics']['test_pr_auc']:.3f}"
        )

    # Select the best model by cross-validated AUC for the reported artifacts.
    best_name = max(results, key=lambda m: results[m]["cv_roc_auc_mean"])
    best = runs[best_name]
    results["selected_model"] = best_name
    print(f"\nSelected model (by CV AUC): {best_name}")

    _save_roc(best["y_test"], best["proba"], best["metrics"]["test_roc_auc"])
    importances = _save_importance(best["pipe"], best["X_test"], best["y_test"])
    results["top_features"] = importances[:8]

    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved metrics.json, roc_curve.png, feature_importance.png to {REPORTS}/")
    print("\nTop churn drivers:")
    for f in importances[:6]:
        print(f"  {f['feature']:20s} {f['importance']:.4f}")


if __name__ == "__main__":
    main()
