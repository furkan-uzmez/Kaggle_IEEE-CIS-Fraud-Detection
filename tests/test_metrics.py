import numpy as np
from ieee_fraud.eval.metrics import binary_ranking_metrics


def test_perfect_ranking_scores_one():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    m = binary_ranking_metrics(y, s)
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0


def test_returns_both_keys():
    y = np.array([0, 1, 0, 1])
    s = np.array([0.4, 0.6, 0.3, 0.7])
    m = binary_ranking_metrics(y, s)
    assert set(m) >= {"roc_auc", "pr_auc"}
