"""Model definition, evaluation, drift and promotion logic (pure pandas / scikit-learn).

Keeping this module free of Spark and MLflow makes it fast to unit test anywhere.
"""

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RISK_TIERS = {"High": 0.30, "Medium": 0.15}


def build_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    model_type: str = "hgb",
    random_state: int = 42,
) -> Pipeline:
    """Preprocessing + classifier in a single sklearn Pipeline (no train/serve skew).

    model_type: ``logreg`` (interpretable baseline) or ``hgb`` (gradient boosting).
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    pre = ColumnTransformer(
        [("num", numeric, list(numeric_features)), ("cat", categorical, list(categorical_features))]
    )
    if model_type == "logreg":
        # No class re-weighting: we want calibrated probabilities for risk tiers.
        clf = LogisticRegression(max_iter=1000, random_state=random_state)
    elif model_type == "hgb":
        clf = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return Pipeline([("preprocess", pre), ("classifier", clf)])


def _top_k_mask(y_score: np.ndarray, k: float) -> np.ndarray:
    n_top = max(1, int(round(len(y_score) * k)))
    order = np.argsort(-np.asarray(y_score), kind="stable")
    mask = np.zeros(len(y_score), dtype=bool)
    mask[order[:n_top]] = True
    return mask


def recall_at_top_k(y_true, y_score, k: float = 0.1) -> float:
    """Share of all readmissions captured when care managers review the top-k% riskiest patients."""
    y_true = np.asarray(y_true)
    positives = y_true.sum()
    if positives == 0:
        return 0.0
    return float(y_true[_top_k_mask(y_score, k)].sum() / positives)


def precision_at_top_k(y_true, y_score, k: float = 0.1) -> float:
    y_true = np.asarray(y_true)
    return float(y_true[_top_k_mask(y_score, k)].mean())


def evaluate_classifier(y_true, y_score, top_k: float = 0.1) -> Dict[str, float]:
    """Discrimination, calibration and operational (top-k) metrics."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, y_score)),
        "recall_at_top10pct": recall_at_top_k(y_true, y_score, top_k),
        "precision_at_top10pct": precision_at_top_k(y_true, y_score, top_k),
        "prevalence": float(y_true.mean()),
    }


def subgroup_auc(df: pd.DataFrame, group_col: str, label_col: str, score_col: str, min_rows: int = 50) -> pd.DataFrame:
    """AUROC per subgroup for fairness review; groups with one class or few rows are skipped."""
    rows = []
    for group, g in df.groupby(group_col):
        if len(g) >= min_rows and g[label_col].nunique() == 2:
            rows.append({group_col: group, "n": len(g), "prevalence": g[label_col].mean(), "roc_auc": roc_auc_score(g[label_col], g[score_col])})
    return pd.DataFrame(rows)


def assign_risk_tier(scores, thresholds: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Map probabilities to High / Medium / Low tiers used by care-transition teams."""
    t = thresholds or RISK_TIERS
    s = np.asarray(scores, dtype=float)
    return np.select([s >= t["High"], s >= t["Medium"]], ["High", "Medium"], default="Low")


def population_stability_index(expected, actual, bins: int = 10) -> float:
    """PSI between a baseline (training) and a current (scoring) numeric distribution.

    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant drift.
    """
    expected = pd.Series(expected, dtype=float).dropna().to_numpy()
    actual = pd.Series(actual, dtype=float).dropna().to_numpy()
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e = np.clip(e, 1e-6, None)
    a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def should_promote(candidate_metric: float, champion_metric: Optional[float], min_improvement: float = 0.0) -> bool:
    """Champion/challenger gate: promote when there is no champion or the challenger is better."""
    if champion_metric is None or (isinstance(champion_metric, float) and np.isnan(champion_metric)):
        return True
    return candidate_metric >= champion_metric + min_improvement
