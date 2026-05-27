"""Sanity tests for the churn pipeline."""

from __future__ import annotations

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from churn.data import TARGET, generate_churn_data
from churn.pipeline import build_pipeline


def test_dataset_shape_and_label():
    df = generate_churn_data(n=1000, seed=1)
    assert len(df) == 1000
    assert df[TARGET].isin([0, 1]).all()
    assert 0.1 < df[TARGET].mean() < 0.6  # plausible churn rate


def test_dataset_is_reproducible():
    a = generate_churn_data(n=500, seed=7)
    b = generate_churn_data(n=500, seed=7)
    assert a.equals(b)


def test_model_beats_random():
    df = generate_churn_data(n=4000, seed=3)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    pipe = build_pipeline("gradient_boosting").fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
    assert auc > 0.7  # clearly better than chance (0.5)


def test_unknown_model_raises():
    import pytest

    with pytest.raises(ValueError):
        build_pipeline("not-a-model")
