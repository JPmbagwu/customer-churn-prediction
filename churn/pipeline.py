"""Model pipelines: preprocessing + estimator, built with scikit-learn."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(model: str = "gradient_boosting") -> Pipeline:
    """Return a full preprocessing + classifier pipeline.

    Args:
        model: "logistic" for an interpretable baseline, or
            "gradient_boosting" for the stronger model.
    """
    if model == "logistic":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    elif model == "gradient_boosting":
        clf = HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=300, max_depth=4, random_state=42
        )
    else:
        raise ValueError(f"unknown model: {model!r}")

    return Pipeline([("prep", _preprocessor()), ("clf", clf)])
