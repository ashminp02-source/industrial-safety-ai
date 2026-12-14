# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Train the machine-failure models and write an evaluation report.

Usage::

    python -m safetyai.maintenance.train                 # official UCI data
    python -m safetyai.maintenance.train --source simulated
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from safetyai import __version__
from safetyai.config import MAINTENANCE_MODEL_PATH, REPORTS_DIR, ensure_dirs
from safetyai.maintenance.data import load_dataset
from safetyai.maintenance.features import FEATURES, build_features

# RNF is random by construction (0.1% noise), so it is not learnable.
PREDICTED_MODES = ["TWF", "HDF", "PWF", "OSF"]


def make_model(seed: int = 42) -> HistGradientBoostingClassifier:
    # Regularised against overfitting: small trees, a minimum leaf size, an L2 penalty and
    # early stopping on an internal validation split.
    return HistGradientBoostingClassifier(
        max_iter=500, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=30, class_weight="balanced", random_state=seed,
    )


def best_threshold(y_true: np.ndarray, proba: np.ndarray, beta: float = 2.0) -> float:
    """Threshold maximising F-beta. beta=2 weights recall higher: a missed failure costs more
    than an unneeded inspection."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    fb = (1 + beta**2) * precision * recall / np.clip(beta**2 * precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(fb[:-1])])


def binary_metrics(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "threshold": round(threshold, 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "f2": round(fbeta_score(y_true, pred, beta=2), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(df: pd.DataFrame, source: str, seed: int = 42, out_path: Path = MAINTENANCE_MODEL_PATH,
          reports_dir: Path = REPORTS_DIR) -> dict:
    x = build_features(df)
    y = df["Machine failure"].to_numpy()
    modes = df[PREDICTED_MODES].to_numpy()

    x_tr, x_te, y_tr, y_te, m_tr, m_te = train_test_split(
        x, y, modes, test_size=0.2, stratify=y, random_state=seed
    )
    # Hold part of training data out to pick the alert threshold (never tune on test).
    x_fit, x_cal, y_fit, y_cal = train_test_split(
        x_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=seed
    )

    # Baseline: logistic regression on the same features.
    baseline = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
    )
    baseline.fit(x_fit, y_fit)
    base_thr = best_threshold(y_cal, baseline.predict_proba(x_cal)[:, 1])
    base_metrics = binary_metrics(y_te, baseline.predict_proba(x_te)[:, 1], base_thr)

    model = make_model(seed).fit(x_fit, y_fit)
    threshold = best_threshold(y_cal, model.predict_proba(x_cal)[:, 1])
    test_proba = model.predict_proba(x_te)[:, 1]
    metrics = binary_metrics(y_te, test_proba, threshold)

    # Overfitting check: the same model scored on data it was trained on vs. unseen test data.
    train_metrics = binary_metrics(y_fit, model.predict_proba(x_fit)[:, 1], threshold)
    overfit = {
        k: {"train": train_metrics[k], "test": metrics[k],
            "gap": round(train_metrics[k] - metrics[k], 4)}
        for k in ("accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "recall")
    }

    # Tool-wear failures happen at a random point of the 200-240 min replacement window and
    # random failures are 0.1% noise, so neither is predictable from one reading. Recall on
    # failures with a physical cause (heat, power, overstrain) shows what the model can learn.
    test_pred = test_proba >= threshold
    physical = m_te[:, 1:].max(axis=1) == 1  # HDF, PWF, OSF
    unpredictable_only = (y_te == 1) & ~physical
    failure_breakdown = {
        "physical_failures": int(physical.sum()),
        "physical_failures_caught": int(test_pred[physical].sum()),
        "recall_physical_failures": round(float(test_pred[physical].mean()), 4),
        "tool_wear_or_random_only_failures": int(unpredictable_only.sum()),
        "tool_wear_or_random_only_caught": int(test_pred[unpredictable_only].sum()),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_pr_auc = cross_val_score(make_model(seed), x_tr, y_tr, cv=cv, scoring="average_precision")

    imp = permutation_importance(model, x_te, y_te, scoring="average_precision",
                                 n_repeats=5, random_state=seed)
    importance = dict(sorted(
        zip(FEATURES, imp.importances_mean.round(4).tolist()), key=lambda kv: -kv[1]
    ))

    # Failure-mode model (multi-label) to tell maintenance *what* is likely to fail.
    mode_model = MultiOutputClassifier(make_model(seed)).fit(x_tr, m_tr)
    mode_pred = mode_model.predict(x_te)
    mode_metrics = {
        m: {
            "support": int(m_te[:, i].sum()),
            "f1": round(f1_score(m_te[:, i], mode_pred[:, i], zero_division=0), 4),
            "recall": round(recall_score(m_te[:, i], mode_pred[:, i], zero_division=0), 4),
        }
        for i, m in enumerate(PREDICTED_MODES)
    }

    # Refit the final failure model on all training data with the chosen threshold.
    model = make_model(seed).fit(x_tr, y_tr)

    report = {
        "data_source": source,
        "n_rows": int(len(df)),
        "failure_rate": round(float(y.mean()), 4),
        "test_size": int(len(y_te)),
        "model": "HistGradientBoostingClassifier",
        "test_metrics": metrics,
        "failure_breakdown_test": failure_breakdown,
        "overfitting_check": overfit,
        "baseline_logreg_test_metrics": base_metrics,
        "cv5_pr_auc_mean": round(float(cv_pr_auc.mean()), 4),
        "cv5_pr_auc_std": round(float(cv_pr_auc.std()), 4),
        "permutation_importance_pr_auc": importance,
        "failure_mode_metrics": mode_metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": __version__,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model, "mode_model": mode_model, "threshold": threshold,
        "features": FEATURES, "modes": PREDICTED_MODES, "report": report,
    }, out_path)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"maintenance_metrics_{source}.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", choices=["uci", "csv", "simulated"], default="uci")
    p.add_argument("--csv", type=Path, help="Path to ai4i2020.csv when --source csv")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    ensure_dirs()
    df = load_dataset(args.source, path=args.csv, seed=args.seed)
    report = train(df, source=args.source, seed=args.seed)
    print(json.dumps({k: report[k] for k in
                      ("data_source", "n_rows", "failure_rate", "test_metrics",
                       "failure_breakdown_test", "overfitting_check",
                       "baseline_logreg_test_metrics", "cv5_pr_auc_mean", "cv5_pr_auc_std",
                       "permutation_importance_pr_auc", "failure_mode_metrics")}, indent=2))
    print(f"Saved model to {MAINTENANCE_MODEL_PATH}")


if __name__ == "__main__":
    main()
