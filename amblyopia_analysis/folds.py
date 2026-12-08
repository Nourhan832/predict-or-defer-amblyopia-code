"""Nested stratified cross-validation plans, built in memory.

Outer: StratifiedKFold(5, shuffle=True, random_state=42), folds numbered 1-5.
Inner: StratifiedKFold(4, shuffle=True, random_state=42 + outer_fold) on the
outer-training patients. Fold assignments are never written to disk by this
package; they are recomputed from the input row order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .schema import ID_COLUMN

OUTER_SPLITS = 5
INNER_SPLITS = 4
SEED = 42


def outer_fold_numbers(y) -> np.ndarray:
    y = np.asarray(y)
    folds = np.zeros(len(y), dtype=int)
    splitter = StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED)
    for fold, (_, test) in enumerate(splitter.split(np.zeros((len(y), 1)), y), 1):
        folds[test] = fold
    return folds


def build_plans(table: pd.DataFrame) -> list[dict]:
    """Return 5 outer plans followed by 4 inner plans per outer fold.

    Each plan: kind ('outer'/'inner'), outer_fold, inner_fold (0 for outer),
    fit_ids and prediction_ids (identifier lists).
    """
    ids = table[ID_COLUMN].to_numpy()
    y = table["y_true"].to_numpy()
    outer = outer_fold_numbers(y)
    plans = []
    for fold in range(1, OUTER_SPLITS + 1):
        train = np.flatnonzero(outer != fold)
        test = np.flatnonzero(outer == fold)
        plans.append(dict(kind="outer", outer_fold=fold, inner_fold=0,
                          fit_ids=ids[train].tolist(), prediction_ids=ids[test].tolist()))
    for fold in range(1, OUTER_SPLITS + 1):
        train = np.flatnonzero(outer != fold)
        splitter = StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=SEED + fold)
        for inner, (itr, iva) in enumerate(splitter.split(np.zeros((len(train), 1)), y[train]), 1):
            plans.append(dict(kind="inner", outer_fold=fold, inner_fold=inner,
                              fit_ids=ids[train[itr]].tolist(), prediction_ids=ids[train[iva]].tolist()))
    check_plans(plans, table)
    return plans


def check_plans(plans: list[dict], table: pd.DataFrame) -> None:
    """Assert disjointness and that inner plans never touch the outer test fold."""
    all_ids = set(table[ID_COLUMN])
    outer_tests = {p["outer_fold"]: set(p["prediction_ids"]) for p in plans if p["kind"] == "outer"}
    covered = set()
    for test in outer_tests.values():
        assert not covered & test, "outer test folds overlap"
        covered |= test
    assert covered == all_ids, "outer test folds do not cover every patient"
    for plan in plans:
        fit, held = set(plan["fit_ids"]), set(plan["prediction_ids"])
        assert len(fit) == len(plan["fit_ids"]) and len(held) == len(plan["prediction_ids"])
        assert not fit & held, "fit and prediction sets overlap"
        if plan["kind"] == "inner":
            assert not (fit | held) & outer_tests[plan["outer_fold"]], "inner plan touches outer test fold"
    for fold, test in outer_tests.items():
        inner_held = [set(p["prediction_ids"]) for p in plans if p["kind"] == "inner" and p["outer_fold"] == fold]
        union = set().union(*inner_held)
        assert sum(map(len, inner_held)) == len(union) == len(all_ids - test)
