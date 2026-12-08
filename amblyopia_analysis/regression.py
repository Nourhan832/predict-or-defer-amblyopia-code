"""Final-vision regression for patients accepted by the primary gate.

Two-branch method: within each outer fold, two regressors are fitted on the
outer-training patients split by their *observed* outcome:
  route 1 (improved)      median-imputed random-forest regressor
  route 0 (not improved)  median-imputed, standardised median (quantile 0.5)
                          linear regression
Each accepted test patient is then sent to the branch given by the gate's
prediction, so a wrongly routed patient is predicted by the wrong branch.
The target is final logMAR. The outer test fold is never used for fitting.

Benchmarks on the same accepted patients:
  no change   predicted final logMAR = baseline logMAR
  pooled RF   one random-forest regressor per outer fold on all training patients

Clipping policies:
  raw_only                     report raw predictions (primary)
  training_range_sensitivity   additionally clip raw predictions to
                               [0, maximum final logMAR in the training fold]

A prediction violates its route when route 1 predicts final logMAR above
baseline - 0.15, or route 0 predicts final logMAR at or below it. No
prediction intervals are produced.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .folds import SEED
from .gating import PRIMARY
from .risk_coverage import BOOTSTRAPS, CHUNK
from .schema import BASELINE_LOGMAR, FINAL_LOGMAR, ID_COLUMN, IMPROVEMENT_THRESHOLD, SETTINGS

CLIPPING_POLICIES = ("raw_only", "training_range_sensitivity")
MIN_BRANCH_SIZE = 5
METHODS = {"two_branch": "raw_prediction", "no_change": "no_change_prediction"}
COMPARISONS = (("pooled_rf_minus_two_branch", "pooled_rf_prediction", "raw_prediction"),
               ("pooled_rf_minus_no_change", "pooled_rf_prediction", "no_change_prediction"),
               ("two_branch_minus_no_change", "raw_prediction", "no_change_prediction"))


def rf_regressor(n_estimators: int = 500) -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("regressor", RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=2,
                                                         random_state=SEED, n_jobs=-1))])


def median_regressor() -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                     ("regressor", QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs"))])


def route_model(route: int, n_estimators: int = 500) -> Pipeline:
    return rf_regressor(n_estimators) if route == 1 else median_regressor()


def two_branch(table: pd.DataFrame, routes: pd.DataFrame, setting: str, gate: str = PRIMARY,
               clipping_policy: str = "raw_only", n_estimators: int = 500):
    """Per-patient predictions for gate-accepted patients, and a fit audit table.

    ``table`` is the validated input table (``schema.validate``) and
    ``routes`` the routes table from ``gating.apply_gates`` for ``setting``.
    """
    assert clipping_policy in CLIPPING_POLICIES
    columns = SETTINGS[setting]
    data = table.set_index(ID_COLUMN)
    X = data[columns].apply(pd.to_numeric, errors="raise")
    target = data[FINAL_LOGMAR].astype(float).round(3)
    label = data["y_true"].astype(int)
    r = routes[routes["gate"].eq(gate)].set_index(ID_COLUMN)
    fold_of = r["outer_fold"]
    accepted = r[r["accepted"].astype(bool)]

    parts, audit = [], []
    for fold in sorted(fold_of.unique()):
        train_ids = fold_of.index[fold_of.ne(fold)]
        test_fold = set(fold_of.index[fold_of.eq(fold)])
        assert set(train_ids).isdisjoint(test_fold)
        test = accepted[accepted["outer_fold"].eq(fold)]
        prediction = pd.Series(index=test.index, dtype=float)
        for route in (1, 0):
            fit_ids = train_ids[label.loc[train_ids].eq(route).to_numpy()]
            eval_ids = test.index[test["hybrid_prediction"].eq(route).to_numpy()]
            assert len(fit_ids) >= MIN_BRANCH_SIZE, "branch training set too small"
            assert set(fit_ids).isdisjoint(test_fold)
            model = route_model(route, n_estimators).fit(X.loc[fit_ids], target.loc[fit_ids])
            if len(eval_ids):
                prediction.loc[eval_ids] = model.predict(X.loc[eval_ids])
            audit.append(dict(setting=setting, outer_fold=int(fold), training_true_branch=route,
                              training_n=len(fit_ids), evaluated_n=len(eval_ids), predictor_count=len(columns)))
        assert prediction.notna().all()
        part = pd.DataFrame({
            ID_COLUMN: test.index, "outer_fold": int(fold),
            "predicted_route": test["hybrid_prediction"].to_numpy(int),
            "true_route": label.loc[test.index].to_numpy(int),
            "baseline_logMAR": data.loc[test.index, BASELINE_LOGMAR].to_numpy(float),
            "final_target": target.loc[test.index].to_numpy(),
            "raw_prediction": prediction.loc[test.index].to_numpy(),
            "no_change_prediction": data.loc[test.index, BASELINE_LOGMAR].to_numpy(float)})
        part["correctly_routed"] = part["predicted_route"].eq(part["true_route"])
        if clipping_policy == "training_range_sensitivity":
            part["training_range_clipped_prediction"] = part["raw_prediction"].clip(
                lower=0, upper=float(target.loc[train_ids].max()))
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    assert out[ID_COLUMN].is_unique and set(out[ID_COLUMN]) == set(accepted.index)
    return out, pd.DataFrame(audit)


def pooled_rf(table: pd.DataFrame, predictions: pd.DataFrame, routes: pd.DataFrame, setting: str,
              gate: str = PRIMARY, n_estimators: int = 500) -> pd.DataFrame:
    """Add ``pooled_rf_prediction``: one RF per outer fold on all training patients."""
    columns = SETTINGS[setting]
    data = table.set_index(ID_COLUMN)
    X = data[columns].apply(pd.to_numeric, errors="raise")
    target = data[FINAL_LOGMAR].astype(float).round(3)
    fold_of = routes[routes["gate"].eq(gate)].set_index(ID_COLUMN)["outer_fold"]
    d = predictions.set_index(ID_COLUMN)
    pooled = pd.Series(index=d.index, dtype=float)
    for fold in sorted(fold_of.unique()):
        train_ids = fold_of.index[fold_of.ne(fold)]
        test_ids = d.index[d["outer_fold"].eq(fold).to_numpy()]
        assert set(train_ids).isdisjoint(test_ids)
        if len(test_ids):
            model = rf_regressor(n_estimators).fit(X.loc[train_ids], target.loc[train_ids])
            pooled.loc[test_ids] = model.predict(X.loc[test_ids])
    assert pooled.notna().all()
    return d.assign(pooled_rf_prediction=pooled).reset_index()


def metrics(frame: pd.DataFrame, predcol: str) -> dict:
    n = len(frame)
    if n == 0:
        return dict(n=0, MAE_logMAR=np.nan, RMSE_logMAR=np.nan, R2=np.nan, median_absolute_error_logMAR=np.nan,
                    route_violations=0, route_violation_percent=np.nan)
    y = frame["final_target"].to_numpy()
    p = frame[predcol].to_numpy()
    bound = frame["baseline_logMAR"].to_numpy() - IMPROVEMENT_THRESHOLD
    violation = np.where(frame["predicted_route"].eq(1), p > bound, p <= bound)
    return dict(n=n, MAE_logMAR=float(mean_absolute_error(y, p)),
                RMSE_logMAR=float(np.sqrt(mean_squared_error(y, p))),
                R2=float(r2_score(y, p)) if n >= 2 else np.nan,
                median_absolute_error_logMAR=float(median_absolute_error(y, p)),
                route_violations=int(violation.sum()), route_violation_percent=float(100 * violation.mean()))


def groups(d: pd.DataFrame) -> dict:
    """Boolean masks for the reported subgroups."""
    right = d["correctly_routed"].astype(bool)
    route = d["predicted_route"]
    out = {"overall": np.ones(len(d), bool), "predicted_improved": route.eq(1).to_numpy(),
           "predicted_non_improved": route.eq(0).to_numpy(), "correctly_routed": right.to_numpy(),
           "incorrectly_routed": (~right).to_numpy()}
    for r in (1, 0):
        for ok in (True, False):
            out[f"route_{r}_correct_{ok}"] = (route.eq(r) & right.eq(ok)).to_numpy()
    return out


def method_columns(d: pd.DataFrame) -> dict:
    cols = dict(METHODS)
    if "pooled_rf_prediction" in d:
        cols["pooled_rf"] = "pooled_rf_prediction"
    if "training_range_clipped_prediction" in d:
        cols["training_range_clipping_sensitivity"] = "training_range_clipped_prediction"
    return cols


def metric_tables(d: pd.DataFrame, setting: str):
    """(subgroup metrics, per-outer-fold metrics) for every available method."""
    cols = method_columns(d)
    by_group = [dict(setting=setting, group=g, method=m, **metrics(d[mask], c))
                for g, mask in groups(d).items() for m, c in cols.items()]
    by_fold = [dict(setting=setting, outer_fold=int(f), method=m, **metrics(part, c))
               for f, part in d.groupby("outer_fold") for m, c in cols.items()]
    return pd.DataFrame(by_group), pd.DataFrame(by_fold)


def _mean_difference_interval(diff: np.ndarray, rng, n_boot: int, chunk: int = CHUNK):
    n = len(diff)
    if n == 0:
        return np.nan, np.nan, np.nan
    out = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        w = rng.multinomial(n, np.full(n, 1 / n), size=size)
        out[start:start + size] = (w @ diff) / n
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def paired_bootstrap(d: pd.DataFrame, setting: str, setting_index: int = 0,
                     n_boot: int = BOOTSTRAPS, seed: int = SEED) -> pd.DataFrame:
    """Paired percentile intervals for differences in mean absolute error (first minus second).

    Patients are resampled within each subgroup; predictions are held fixed.
    Needs ``pooled_rf_prediction`` (see ``pooled_rf``).
    """
    rows = []
    errors = {c: np.abs(d[c].to_numpy() - d["final_target"].to_numpy())
              for c in ("pooled_rf_prediction", "raw_prediction", "no_change_prediction")}
    for gi, (group, mask) in enumerate(groups(d).items()):
        for ci, (label, a, b) in enumerate(COMPARISONS):
            rng = np.random.default_rng([seed, setting_index, gi, ci])
            diff = (errors[a] - errors[b])[mask]
            mean, lo, hi = _mean_difference_interval(diff, rng, n_boot)
            rows.append(dict(setting=setting, group=group, comparison=label, n=int(mask.sum()),
                             MAE_difference_logMAR=mean, CI95_lower=lo, CI95_upper=hi,
                             patients_first_better=int((diff < 0).sum()),
                             patients_second_better=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                             bootstrap_replicates=n_boot))
    return pd.DataFrame(rows)
