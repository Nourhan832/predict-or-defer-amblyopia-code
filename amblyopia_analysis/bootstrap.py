"""Paired bootstrap for accepted-case accuracy: gate versus coverage-matched model.

For every (setting, gate, comparator) the comparator accepts the same number
of patients as the gate: its most confident patients, ties broken by
identifier. Patients are then resampled with replacement (multinomial
weights), with predictions, acceptance masks and GPT votes held fixed. One
weight vector per replicate is shared by every comparison in every setting,
so the settings must contain the same patients.

The coverage-matched comparator is descriptive: it uses the gate's realised
accepted count, which is not known before the gate is applied. Intervals are
pointwise, unadjusted 95% percentile intervals of the accuracy difference in
percentage points. Replicates in which either accepted set receives zero
weight are undefined and counted separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .gating import COMPARATORS, top_k
from .risk_coverage import BOOTSTRAPS, SEED, multinomial_weights
from .schema import ID_COLUMN


def _comparison_arrays(outer: pd.DataFrame, gate: pd.Series, comparator: str) -> np.ndarray:
    """Four per-patient indicator columns: gate accepted/correct, comparator accepted/correct."""
    rows = len(outer)
    gate_accept = gate["accepted"].to_numpy(bool)
    gate_right = gate_accept & (gate["hybrid_prediction"].to_numpy() == gate["y_true"].to_numpy())
    k = int(gate_accept.sum())
    chosen = top_k(outer, comparator, k)
    comp_accept = np.zeros(rows, bool)
    comp_accept[outer.index.get_indexer(chosen.index)] = True
    comp_right = comp_accept & (outer[f"{comparator}_pred"].to_numpy() == outer["y_true"].to_numpy())
    return np.column_stack([gate_accept, gate_right, comp_accept, comp_right]).astype(float)


def paired_accuracy_bootstrap(outer_by_setting: dict, routes_by_setting: dict,
                              n_boot: int = BOOTSTRAPS, seed: int = SEED,
                              comparators=COMPARATORS) -> pd.DataFrame:
    """Percentile intervals for gate minus comparator accepted-case accuracy.

    ``outer_by_setting``  setting -> outer-fold table (one row per patient)
    ``routes_by_setting`` setting -> routes table from ``gating.apply_gates``
    """
    settings = list(outer_by_setting)
    frames, ids = {}, None
    for s in settings:
        o = outer_by_setting[s].sort_values(ID_COLUMN, kind="mergesort").reset_index(drop=True)
        if ids is None:
            ids = o[ID_COLUMN].tolist()
        assert o[ID_COLUMN].tolist() == ids, "settings must contain the same patients"
        frames[s] = o

    keys, arrays, rows = [], [], []
    for s in settings:
        outer = frames[s]
        routes = routes_by_setting[s]
        for gate_label in sorted(routes["gate"].unique()):
            gate = (routes[routes["gate"].eq(gate_label)].set_index(ID_COLUMN)
                    .loc[ids].reset_index())
            for comparator in comparators:
                a = _comparison_arrays(outer, gate, comparator)
                hd, hc, cd, cc = a.sum(axis=0)
                keys.append((s, gate_label, comparator))
                arrays.append(a)
                rows.append(dict(setting=s, gate=gate_label, comparator=comparator,
                                 accepted_each=int(hd), coverage_each=hd / len(ids),
                                 hybrid_correct=int(hc), comparator_correct=int(cc),
                                 correct_count_difference=int(hc - cc),
                                 accuracy_difference_pp=100 * (hc / hd - cc / cd) if hd and cd else np.nan))

    values = np.empty((len(keys), n_boot))
    row = 0
    for block in multinomial_weights(len(ids), n_boot, seed):
        block = block.astype(float)
        for j, a in enumerate(arrays):
            hd, hc, cd, cc = (block @ a).T
            with np.errstate(divide="ignore", invalid="ignore"):
                v = 100 * (hc / hd - cc / cd)
            v[(hd == 0) | (cd == 0)] = np.nan
            values[j, row:row + len(block)] = v
        row += len(block)

    out = pd.DataFrame(rows)
    lower, upper, invalid = [], [], []
    for v in values:
        bad = int(np.isnan(v).sum())
        lo, hi = (np.nanquantile(v, [.025, .975]) if bad < len(v) else (np.nan, np.nan))
        lower.append(float(lo))
        upper.append(float(hi))
        invalid.append(bad)
    out["CI95_lower_pp"] = lower
    out["CI95_upper_pp"] = upper
    out["CI_includes_zero"] = [bool(lo <= 0 <= hi) for lo, hi in zip(lower, upper)]
    out["bootstrap_replicates"] = n_boot
    out["invalid_zero_denominator_draws"] = invalid
    return out
