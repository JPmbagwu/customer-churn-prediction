# Customer Churn Prediction

> An end-to-end machine-learning project: generate a realistic labeled dataset, build a leak-free preprocessing + modeling pipeline, compare an interpretable baseline against gradient boosting with cross-validation, and explain *why* customers churn with permutation importance.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

## The problem

Retaining a customer is far cheaper than acquiring one. The task: predict which customers are at risk of churning *and* surface the drivers behind it, so a retention team knows both **who** to target and **what** to fix.

## Results

Two models, 5-fold cross-validated on the training split, evaluated on a held-out 25% test set:

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|-------|:----------:|:------------:|:-----------:|
| Logistic Regression (baseline) | **0.792 ± 0.007** | **0.774** | 0.637 |
| Gradient Boosting (HistGBM) | 0.764 ± 0.009 | 0.760 | 0.623 |

The pipeline auto-selects the best model by CV AUC. Here the **logistic baseline wins** — a useful reminder that a well-specified linear model can beat a heavier one when the signal is close to linear, and it stays fully interpretable.

### What drives churn

Permutation importance (drop in ROC-AUC when a feature is shuffled) on the held-out set:

![Feature importance](reports/feature_importance.png)

**Contract type** and **tenure** dominate: month-to-month customers and newer accounts churn most — the clearest levers for a retention program.

![ROC curve](reports/roc_curve.png)

## How it's built

```
churn/
├── data.py       # reproducible, seeded synthetic dataset with a plausible churn signal
├── pipeline.py   # ColumnTransformer (scale numeric + one-hot categoricals) + classifier
└── train.py      # CV, held-out evaluation, model selection, plots, metrics.json
```

- **No leakage.** Scaling and encoding live *inside* the `Pipeline`, so they're fit on training folds only — never on the test set.
- **Honest evaluation.** Stratified train/test split, 5-fold CV, and both ROC-AUC and PR-AUC (the latter matters under class imbalance).
- **Explainability.** Permutation importance is model-agnostic and measured on held-out data, not training data.
- **Reproducible.** Every random step is seeded; `metrics.json` is regenerated from scratch.

## Reproduce it

```bash
pip install -r requirements-dev.txt
PYTHONPATH=. python churn/train.py     # writes reports/{metrics.json,roc_curve.png,feature_importance.png}
pytest -q                              # pipeline sanity tests
```

> **Note:** the dataset is synthetic ([`churn/data.py`](churn/data.py)) — generated with realistic relationships so the whole project runs end-to-end with zero external downloads. The model recovers the drivers baked into the generator, which is exactly the check you want.

## Tech

`Python` · `scikit-learn` (Pipeline, ColumnTransformer, HistGradientBoosting, permutation importance) · `pandas` · `NumPy` · `matplotlib` · `pytest` · `ruff`

---
*Built by [Johnpaul M (@JPmbagwu)](https://github.com/JPmbagwu).*
