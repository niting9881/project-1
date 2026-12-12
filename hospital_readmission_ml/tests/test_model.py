"""Unit tests for the model pipeline, metrics, drift and promotion logic (no Spark needed)."""

import numpy as np
import pandas as pd
import pytest

from readmission.model import (
    assign_risk_tier,
    build_pipeline,
    evaluate_classifier,
    population_stability_index,
    recall_at_top_k,
    should_promote,
    subgroup_auc,
)

NUM = ["age", "los"]
CAT = ["dispo"]


@pytest.fixture
def toy_data():
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n).astype(float),
            "los": rng.integers(1, 15, n).astype(float),
            "dispo": rng.choice(["Home", "SNF", "AMA"], n),
        }
    )
    X.loc[::10, "los"] = np.nan  # missing values must be handled inside the pipeline
    logit = 0.04 * (X["age"] - 50) + 0.8 * (X["dispo"] == "AMA")
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


@pytest.mark.parametrize("model_type", ["logreg", "hgb"])
def test_pipeline_fits_and_predicts_probabilities(toy_data, model_type):
    X, y = toy_data
    pipe = build_pipeline(NUM, CAT, model_type=model_type).fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))
    # unseen category at inference time must not break scoring
    unseen = X.head(3).assign(dispo="Hospice")
    assert pipe.predict_proba(unseen).shape == (3, 2)


def test_unknown_model_type_raises():
    with pytest.raises(ValueError):
        build_pipeline(NUM, CAT, model_type="svm")


def test_evaluate_classifier_perfect_scores():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 0, 0])
    m = evaluate_classifier(y, y.astype(float))
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["brier"] == pytest.approx(0.0)
    assert m["prevalence"] == pytest.approx(0.3)


def test_recall_at_top_k():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    s = np.array([0.9, 0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.8])
    assert recall_at_top_k(y, s, k=0.2) == pytest.approx(2 / 3)
    assert recall_at_top_k(np.zeros(5), np.ones(5), k=0.2) == 0.0


def test_assign_risk_tier():
    assert list(assign_risk_tier([0.05, 0.15, 0.29, 0.30, 0.9])) == ["Low", "Medium", "Medium", "High", "High"]


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 5000)
    assert population_stability_index(base, rng.normal(0, 1, 5000)) < 0.05
    assert population_stability_index(base, rng.normal(1.5, 1, 5000)) > 0.25
    assert population_stability_index(np.ones(100), np.ones(100)) == 0.0


def test_should_promote():
    assert should_promote(0.70, None) is True
    assert should_promote(0.70, float("nan")) is True
    assert should_promote(0.72, 0.70) is True
    assert should_promote(0.69, 0.70) is False
    assert should_promote(0.705, 0.70, min_improvement=0.01) is False


def test_subgroup_auc_skips_single_class_groups():
    df = pd.DataFrame(
        {"g": ["a"] * 60 + ["b"] * 60, "y": [0, 1] * 30 + [0] * 60, "s": np.linspace(0, 1, 120)}
    )
    out = subgroup_auc(df, "g", "y", "s")
    assert list(out["g"]) == ["a"]
