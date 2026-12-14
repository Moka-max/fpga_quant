"""
Phase 4C: Evaluation Metrics & Baselines for Classical Linear SSM.

Evaluates:
  1. Zero-return baseline
  2. Linear regression / Logistic baseline (last valid snapshot + mask)
  3. Classical Linear SSM

Reports regression (MAE, RMSE, Directional Accuracy, R^2) and 3-class
classification (Accuracy, Precision, Recall, F1-score, Confusion Matrix)
separately for Train, Validation, and Test splits.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if np.var(y_true) > 0 else 0.0

    # Directional accuracy on non-zero true returns
    nz = y_true != 0.0
    if np.any(nz):
        dir_acc = float(np.mean(np.sign(y_pred[nz]) == np.sign(y_true[nz])))
    else:
        dir_acc = 0.0
    return {"mae": mae, "rmse": rmse, "dir_acc": dir_acc, "r2": r2}


def compute_classification_metrics(y_true_lbl: np.ndarray, y_pred_lbl: np.ndarray) -> dict[str, object]:
    return {
        "accuracy": float(accuracy_score(y_true_lbl, y_pred_lbl)),
        "precision_macro": float(precision_score(y_true_lbl, y_pred_lbl, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true_lbl, y_pred_lbl, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true_lbl, y_pred_lbl, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true_lbl, y_pred_lbl, labels=[0, 1, 2]).tolist(),
    }


def evaluate_zero_baseline(
    y_ret: np.ndarray,
    y_lbl: np.ndarray,
) -> dict[str, object]:
    y_pred = np.zeros_like(y_ret)
    y_pred_lbl = np.ones_like(y_lbl)  # NEUTRAL = 1
    return {
        "regression": compute_regression_metrics(y_ret, y_pred),
        "classification": compute_classification_metrics(y_lbl, y_pred_lbl),
    }


def evaluate_linear_baseline(
    X_tr: np.ndarray, M_tr: np.ndarray, y_tr_ret: np.ndarray, y_tr_lbl: np.ndarray,
    X_va: np.ndarray, M_va: np.ndarray, y_va_ret: np.ndarray, y_va_lbl: np.ndarray,
    X_te: np.ndarray, M_te: np.ndarray, y_te_ret: np.ndarray, y_te_lbl: np.ndarray,
    seed: int = 42,
) -> dict[str, dict[str, object]]:
    """Fit Ridge + LogisticRegression on last-step features [X_last, mask_last] on Train only."""
    def _last(X: np.ndarray, M: np.ndarray) -> np.ndarray:
        return np.concatenate([X[:, -1, :], M[:, -1, :].astype(np.float32)], axis=-1)

    tr_f, va_f, te_f = _last(X_tr, M_tr), _last(X_va, M_va), _last(X_te, M_te)

    reg = Ridge(alpha=1.0, random_state=seed)
    reg.fit(tr_f, y_tr_ret)

    cls = LogisticRegression(max_iter=500, random_state=seed)
    cls.fit(tr_f, y_tr_lbl)

    out: dict[str, dict[str, object]] = {}
    for name, feat, yr, yl in [
        ("train", tr_f, y_tr_ret, y_tr_lbl),
        ("val", va_f, y_va_ret, y_va_lbl),
        ("test", te_f, y_te_ret, y_te_lbl),
    ]:
        out[name] = {
            "regression": compute_regression_metrics(yr, reg.predict(feat)),
            "classification": compute_classification_metrics(yl, cls.predict(feat)),
        }
    return out
