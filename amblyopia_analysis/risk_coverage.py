"""Risk-coverage curves, AURC on a shared coverage range, and its bootstrap.

Input is one row per patient (outer-fold predictions) with ``Code``,
``y_true`` and ``{model}_pred`` / ``{model}_conf`` columns for rf, gpt and
extra_trees. Curves rank patients by confidence (ties broken by identifier)
and accept whole groups of equal confidence together, so a curve has one
point per distinct confidence value. Nothing is extrapolated: AURC is
compared only on the coverage range shared by every curve in every setting.

The bootstrap resamples patients with the predictions, gate masks and GPT
votes held fixed. It describes conditional case-mix uncertainty only; it
does not refit models or request new votes. Intervals are pointwise,
unadjusted 95% percentile intervals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import ID_COLUMN

BOOTSTRAPS = 50_000
CHUNK = 1_000
SEED = 42

# (method label, confidence column, prediction column, restrict to RF-GPT agreement)
METHODS = (
    ("RF", "rf_conf", "rf_pred", False),
    ("Extra Trees", "extra_trees_conf", "extra_trees_pred", False),
    ("Hybrid joint confidence", "joint_conf", "rf_pred", True),
)
COLOURS = {"RF": "#4477AA", "Extra Trees": "#CC6677", "Hybrid joint confidence": "#228833"}
HYBRID = "Hybrid joint confidence"
DIFFERENCES = ((HYBRID, "RF"), (HYBRID, "Extra Trees"), ("Extra Trees", "RF"))


def _trapezoid(y, x) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def add_joint_confidence(d: pd.DataFrame) -> pd.DataFrame:
    """Hybrid score: the smaller of the RF and GPT confidences."""
    d = d.copy()
    d["joint_conf"] = np.minimum(d["rf_conf"], d["gpt_conf"])
    return d


def _ranked(d: pd.DataFrame, score: str, agreement: bool) -> pd.DataFrame:
    z = d[d["rf_pred"].eq(d["gpt_pred"])] if agreement else d
    return z.sort_values([score, ID_COLUMN], ascending=[False, True], kind="mergesort")


def _group_ends(values: np.ndarray) -> np.ndarray:
    """End position (exclusive) of each run of equal values."""
    return np.r_[np.flatnonzero(values[:-1] != values[1:]) + 1, len(values)]


def risk_curve(d: pd.DataFrame, score: str, prediction: str, agreement: bool = False) -> pd.DataFrame:
    """Coverage (share of all patients) and risk (error among accepted) per confidence group."""
    z = _ranked(d, score, agreement)
    if z.empty:
        return pd.DataFrame(columns=["threshold", "accepted", "coverage", "risk"])
    values = z[score].to_numpy()
    right = z[prediction].eq(z["y_true"]).to_numpy(float)
    ends = _group_ends(values)
    return pd.DataFrame({"threshold": values[ends - 1], "accepted": ends,
                         "coverage": ends / len(d), "risk": 1 - np.cumsum(right)[ends - 1] / ends})


def method_curves(d: pd.DataFrame) -> dict:
    return {name: risk_curve(d, score, pred, agree) for name, score, pred, agree in METHODS}


def shared_range(curves_by_setting: dict) -> tuple[float, float]:
    """Coverage interval covered by every curve in every setting."""
    curves = [c for per in curves_by_setting.values() for c in per.values()]
    lower = max(float(c["coverage"].iloc[0]) for c in curves)
    upper = min(float(c["coverage"].iloc[-1]) for c in curves)
    assert lower < upper, "curves share no coverage range"
    return lower, upper


def _integrate(x: np.ndarray, y: np.ndarray, lower: float, upper: float) -> float:
    interior = x[(x > lower) & (x < upper)]
    knots = np.r_[lower, interior, upper]
    return _trapezoid(np.interp(knots, x, y), knots)


def area(curve: pd.DataFrame, lower: float, upper: float) -> tuple[float, float]:
    """(raw AURC, AURC divided by the width of the range) on [lower, upper]."""
    raw = _integrate(curve["coverage"].to_numpy(float), curve["risk"].to_numpy(float), lower, upper)
    return raw, raw / (upper - lower)


def aurc_table(curves_by_setting: dict, lower: float, upper: float) -> pd.DataFrame:
    rows = []
    for setting, curves in curves_by_setting.items():
        for method, c in curves.items():
            raw, norm = area(c, lower, upper)
            rows.append(dict(setting=setting, method=method, shared_min_coverage=lower,
                             shared_max_coverage=upper, raw_AURC_shared=raw, normalized_AURC_shared=norm,
                             minimum_observed_coverage=float(c["coverage"].min()),
                             maximum_observed_coverage=float(c["coverage"].max())))
    return pd.DataFrame(rows)


def curve_points(curves_by_setting: dict) -> pd.DataFrame:
    return pd.concat([c.assign(setting=s, method=m) for s, per in curves_by_setting.items()
                      for m, c in per.items()], ignore_index=True)


def plot_curves(curves_by_setting: dict, lower: float, upper: float, gate_points: dict, path) -> None:
    """One panel per setting. ``gate_points`` maps setting -> (coverage, risk) of the fixed gate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = list(curves_by_setting)
    fig, axes = plt.subplots(1, len(settings), figsize=(6 * len(settings), 4.5), sharey=True, squeeze=False)
    for ax, setting in zip(axes[0], settings):
        ax.axvspan(100 * lower, 100 * upper, color="#eeeeee", zorder=0, label="Shared coverage range")
        for method, c in curves_by_setting[setting].items():
            ax.step(100 * c["coverage"], 100 * c["risk"], where="post", color=COLOURS[method], label=method)
        if setting in gate_points:
            cov, risk = gate_points[setting]
            ax.plot(100 * cov, 100 * risk, marker="*", markersize=14, color="black", linestyle="none",
                    label="Fixed RF+GPT gate")
        ax.set_title(setting.replace("_", " "))
        ax.set_xlabel("Coverage (%)")
        ax.set_xlim(0, 100)
    axes[0][0].set_ylabel("Accepted-case error / risk (%)")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- bootstrap
def curve_parts(d: pd.DataFrame, score: str, prediction: str, agreement: bool):
    """Positions in ``d``, correctness and group ends for the ranked curve."""
    z = _ranked(d, score, agreement)
    position = pd.Index(d[ID_COLUMN]).get_indexer(z[ID_COLUMN])
    assert (position >= 0).all()
    right = z[prediction].eq(z["y_true"]).to_numpy(float)
    return position, right, _group_ends(z[score].to_numpy())


def weighted_area(position, right, ends, weights: np.ndarray, lower: float, upper: float):
    """Normalised AURC for one bootstrap weight vector.

    Returns (raw, normalised, truncated). ``truncated`` is True when the
    replicate's curve does not span the whole shared range; the area is then
    taken over the part it does span. Undefined replicates return NaN.
    """
    n = len(weights)
    w = weights[position]
    cw = np.cumsum(w)[ends - 1]
    cr = np.cumsum(w * right)[ends - 1]
    keep = (cw > 0) & np.r_[True, np.diff(cw) > 0]
    if not keep.any():
        return np.nan, np.nan, True
    x = cw[keep] / n
    y = 1 - cr[keep] / cw[keep]
    lo, hi = max(lower, x[0]), min(upper, x[-1])
    if hi <= lo:
        return np.nan, np.nan, True
    raw = _integrate(x, y, lo, hi)
    return raw, raw / (hi - lo), bool(lo != lower or hi != upper)


def multinomial_weights(n: int, n_boot: int, seed: int = SEED, chunk: int = CHUNK):
    """Yield blocks of patient resampling counts (rows = replicates)."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        size = min(chunk, n_boot - done)
        yield rng.multinomial(n, np.full(n, 1 / n), size=size)
        done += size


def aurc_bootstrap(frames: dict, lower: float, upper: float, point: pd.DataFrame,
                   n_boot: int = BOOTSTRAPS, seed: int = SEED) -> pd.DataFrame:
    """Percentile intervals for normalised AURC and its differences.

    ``frames`` maps setting -> per-patient table; every setting must contain
    the same patients in the same order, so one weight vector is shared by
    all settings and methods within a replicate.

    Output columns ``replicates_with_truncated_shared_range`` and
    ``replicates_undefined`` count differently on difference rows:

    * ``replicates_with_truncated_shared_range`` -- a replicate is truncated
      for a method when its resampled curve does not span the whole shared
      range (its area is then taken over the part it does span). On a
      method row this is that method's count. On a difference row
      ("normalized AURC difference: A - B") it is ``max(count_A, count_B)``,
      the larger of the two method-level counts. It is NOT the number of
      replicates in which A or B was truncated; that number is at least
      this large and is not computed.
    * ``replicates_undefined`` -- replicates whose value is NaN. On a
      difference row this is the number where either method was undefined.
    """
    settings = list(frames)
    ids = frames[settings[0]][ID_COLUMN].tolist()
    for s in settings:
        assert frames[s][ID_COLUMN].tolist() == ids, "settings must list the same patients in the same order"
    parts = {(s, name): curve_parts(frames[s], score, pred, agree)
             for s in settings for name, score, pred, agree in METHODS}
    values = {k: np.empty(n_boot) for k in parts}
    truncated = {k: 0 for k in parts}
    row = 0
    for block in multinomial_weights(len(ids), n_boot, seed):
        for w in block:
            for k, (pos, right, ends) in parts.items():
                _, norm, trunc = weighted_area(pos, right, ends, w.astype(float), lower, upper)
                values[k][row] = norm
                truncated[k] += int(trunc)
            row += 1

    est = point.set_index(["setting", "method"])["normalized_AURC_shared"]
    rows = []
    for (s, name), v in values.items():
        rows.append(dict(setting=s, quantity=f"normalized AURC: {name}", point_estimate=float(est[(s, name)]),
                         CI95_lower=float(np.nanquantile(v, .025)), CI95_upper=float(np.nanquantile(v, .975)),
                         replicates=n_boot, replicates_with_truncated_shared_range=truncated[(s, name)],
                         replicates_undefined=int(np.isnan(v).sum())))
    for s in settings:
        for a, b in DIFFERENCES:
            v = values[(s, a)] - values[(s, b)]
            lo, hi = np.nanquantile(v, .025), np.nanquantile(v, .975)
            rows.append(dict(setting=s, quantity=f"normalized AURC difference: {a} - {b}",
                             point_estimate=float(est[(s, a)] - est[(s, b)]),
                             CI95_lower=float(lo), CI95_upper=float(hi), CI_includes_zero=bool(lo <= 0 <= hi),
                             replicates=n_boot,
                             replicates_with_truncated_shared_range=max(truncated[(s, a)], truncated[(s, b)]),
                             replicates_undefined=int(np.isnan(v).sum())))
    return pd.DataFrame(rows)
