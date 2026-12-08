"""Tabular classifiers, per-plan prediction frames and classification metrics.

Models
  rf                   Random forest (primary tabular model)
  logistic_regression  L2 logistic regression with standardisation
  extra_trees          Extra-trees control
  catboost             Gradient-boosting comparator (outer folds only)

Every model is refit from scratch on each plan's ``fit_ids`` and predicts that
plan's ``prediction_ids``. Probabilities refer to class 1 (improved);
prediction = probability >= 0.5; confidence = max(p, 1 - p).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import ID_COLUMN, SETTINGS

SEED = 42
TABULAR_MODELS = ("rf", "logistic_regression", "extra_trees")

RF_PARAMS = dict(n_estimators=1200, min_samples_split=6, min_samples_leaf=10, max_samples=0.6,
                 max_features=0.5, max_depth=10, criterion="gini",
                 class_weight="balanced_subsample", bootstrap=True, n_jobs=-1, random_state=SEED)
LR_PARAMS = dict(penalty="l2", solver="liblinear", class_weight="balanced", max_iter=2000,
                 random_state=SEED, C=1.0)
ET_PARAMS = dict(n_estimators=600, max_depth=None, min_samples_leaf=2, min_samples_split=6,
                 max_features="sqrt", bootstrap=False, class_weight="balanced",
                 random_state=SEED, n_jobs=-1)
CATBOOST_PARAMS = dict(loss_function="Logloss", eval_metric="AUC", iterations=2000,
                       learning_rate=0.03, depth=6, l2_leaf_reg=3.0, random_state=SEED,
                       verbose=False, use_best_model=False, allow_writing_files=False)

# Reduced ensemble sizes for the quick synthetic demo only (``fast=True``).
FAST_SIZES = {"rf": 150, "extra_trees": 100, "catboost": 150}

CATBOOST_NOTE = ("CatBoost is fit for all 2000 iterations with no eval_set and no early stopping. "
                 "This does not reproduce the thesis test-set-based iteration selection. Class "
                 "weights are computed only from each corresponding training split.")


def make_estimator(model: str, X: pd.DataFrame, y: pd.Series, fast: bool = False):
    """Return an unfitted estimator configured as in the study."""
    if model == "rf":
        params = dict(RF_PARAMS, **({"n_estimators": FAST_SIZES["rf"]} if fast else {}))
        cats = X.select_dtypes(["object", "category"]).columns.tolist()
        nums = [c for c in X.columns if c not in cats]
        prep = ColumnTransformer([("num", "passthrough", nums),
                                  ("cat", OneHotEncoder(handle_unknown="ignore"), cats)],
                                 remainder="drop")
        return Pipeline([("prep", prep), ("rf", RandomForestClassifier(**params))])
    if model == "logistic_regression":
        return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(**LR_PARAMS))])
    if model == "extra_trees":
        params = dict(ET_PARAMS, **({"n_estimators": FAST_SIZES["extra_trees"]} if fast else {}))
        return ExtraTreesClassifier(**params)
    if model == "catboost":
        from catboost import CatBoostClassifier  # optional dependency
        n = len(y)
        c0, c1 = int((y == 0).sum()), int((y == 1).sum())
        params = dict(CATBOOST_PARAMS, class_weights=[n / (2 * c0), n / (2 * c1)])
        if fast:
            params["iterations"] = FAST_SIZES["catboost"]
        return CatBoostClassifier(**params)
    raise ValueError(f"unknown model: {model}")


def add_decisions(frame: pd.DataFrame, model: str) -> pd.DataFrame:
    p = frame[f"{model}_prob"].to_numpy(float)
    frame[f"{model}_pred"] = (p >= 0.5).astype(int)
    frame[f"{model}_conf"] = np.maximum(p, 1 - p)
    return frame


def predict_plans(table: pd.DataFrame, plans: list[dict], setting: str, model: str,
                  fast: bool = False) -> pd.DataFrame:
    """Fit ``model`` on every plan and return one row per (plan, patient).

    CatBoost is run on the outer plans only.
    """
    features = SETTINGS[setting]
    indexed = table.set_index(ID_COLUMN)
    parts = []
    for plan in plans:
        if model == "catboost" and plan["kind"] != "outer":
            continue
        fit = indexed.loc[plan["fit_ids"]]
        held = indexed.loc[plan["prediction_ids"]]
        estimator = make_estimator(model, fit[features], fit["y_true"], fast)
        estimator.fit(fit[features], fit["y_true"])
        prob = estimator.predict_proba(held[features])[:, 1]
        parts.append(pd.DataFrame({
            ID_COLUMN: held.index.to_numpy(), "kind": plan["kind"],
            "outer_fold": plan["outer_fold"], "inner_fold": plan["inner_fold"],
            "y_true": held["y_true"].to_numpy(), f"{model}_prob": prob}))
    return add_decisions(pd.concat(parts, ignore_index=True), model)


def classification_metrics(y_true, prob) -> dict:
    y = np.asarray(y_true, int)
    p = np.asarray(prob, float)
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                f1_improved=f1_score(y, pred, zero_division=0),
                f1_macro=f1_score(y, pred, average="macro", zero_division=0),
                roc_auc=roc_auc_score(y, p), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def metrics_table(outer: pd.DataFrame, setting: str, models, with_model_column: bool) -> pd.DataFrame:
    """Outer-fold metrics. Matches rf_metrics_summary / comparator_metrics columns."""
    rows = []
    for model in models:
        row = {"setting": setting, **classification_metrics(outer["y_true"], outer[f"{model}_prob"])}
        if with_model_column:
            row["model"] = model
        rows.append(row)
    return pd.DataFrame(rows)
