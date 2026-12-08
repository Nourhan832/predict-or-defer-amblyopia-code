"""Run the full analysis pipeline end to end on invented data.

Everything here is synthetic:
  * the cohort comes from ``schema.synthetic_cohort`` (made-up distributions);
  * GPT votes come from ``gpt.simulated_ask`` (a noisy rule on the synthetic
    label), not from any language model. No API call is made: ``gpt.submit``
    is never called and ``urllib.request.urlopen`` is disabled while the demo
    runs (``main`` restores it on return or on an exception).

Model sizes (``fast=True``), regression forests and bootstrap counts are
reduced so the demo finishes in minutes. The numbers it prints describe the
synthetic cohort only and say nothing about the study results.

Usage:  python run_demo.py [--out DIR] [--n 120] [--seed 0] [--n-boot 200]
Outputs (CSV tables and one PNG) go to ``--out``; by default a new temporary
folder is created.

``aurc_bootstrap.csv``, column ``replicates_with_truncated_shared_range``:
on a single-method row, the number of bootstrap replicates whose curve did
not span the whole shared coverage range. On a difference row it is the
LARGER of the two methods' counts, not the number of replicates in which
either method was truncated (that number is at least as large and is not
computed). See ``risk_coverage.aurc_bootstrap``.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from amblyopia_analysis import (bootstrap, gating, gpt, models,  # noqa: E402
                                regression, risk_coverage)
from amblyopia_analysis.folds import build_plans  # noqa: E402
from amblyopia_analysis.schema import ID_COLUMN, SETTINGS, synthetic_cohort  # noqa: E402

KEYS = [ID_COLUMN, "kind", "outer_fold", "inner_fold"]
DEMO_REGRESSION_TREES = 100


def _no_network(*_args, **_kwargs):
    raise RuntimeError("network access is disabled in the synthetic demo")


def predictions(table: pd.DataFrame, plans: list[dict], setting: str, seed: int) -> pd.DataFrame:
    """Tabular model predictions plus simulated GPT votes for every plan."""
    frame = None
    for model in models.TABULAR_MODELS:
        part = models.predict_plans(table, plans, setting, model, fast=True)
        frame = part if frame is None else frame.merge(part.drop(columns="y_true"), on=KEYS,
                                                      how="inner", validate="one_to_one")
    tasks = gpt.build_tasks(table, plans, setting)
    votes = gpt.run_tasks(tasks, gpt.simulated_ask(table, seed=seed))
    merged = frame.merge(votes, on=KEYS, how="inner", validate="one_to_one")
    assert len(merged) == len(frame) == len(votes), "model and GPT rows do not line up"
    return merged


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: new temp folder)")
    parser.add_argument("--n", type=int, default=120, help="synthetic cohort size")
    parser.add_argument("--seed", type=int, default=0, help="seed for cohort and simulated votes")
    parser.add_argument("--n-boot", type=int, default=200, help="bootstrap replicates")
    args = parser.parse_args(argv)

    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="amblyopia_demo_"))
    out.mkdir(parents=True, exist_ok=True)
    # Belt and braces: the demo never calls gpt.submit. urlopen is put back on
    # every exit, including when the demo raises.
    original_urlopen = urllib.request.urlopen
    urllib.request.urlopen = _no_network
    try:
        return _run(args, out)
    finally:
        urllib.request.urlopen = original_urlopen


def _run(args: argparse.Namespace, out: Path) -> int:
    started = time.time()

    table = synthetic_cohort(n=args.n, seed=args.seed)
    plans = build_plans(table)
    print(f"synthetic cohort: {len(table)} patients, {int(table['y_true'].sum())} improved; "
          f"{len(plans)} CV plans")

    outer_by, routes_by, curves_by, frames_by, gate_points = {}, {}, {}, {}, {}
    tables = {name: [] for name in ("cutoffs", "gate_summary", "matched_coverage",
                                    "gpt_vote_split", "model_metrics", "regression_audit",
                                    "regression_metrics", "regression_fold_metrics",
                                    "regression_bootstrap")}
    for index, setting in enumerate(SETTINGS):
        d = predictions(table, plans, setting, seed=args.seed)
        inner, outer = d[d["kind"].eq("inner")], d[d["kind"].eq("outer")].reset_index(drop=True)

        cutoffs, _search = gating.select_cutoffs(inner, setting)
        summary, routes = gating.apply_gates(outer, cutoffs, setting)
        tables["cutoffs"].append(cutoffs)
        tables["gate_summary"].append(summary)
        tables["matched_coverage"].append(gating.matched_coverage(outer, summary, setting))
        tables["gpt_vote_split"].append(gating.accuracy_by_vote_split(outer, setting))
        tables["model_metrics"].append(models.metrics_table(
            outer, setting, (*models.TABULAR_MODELS, "gpt"), with_model_column=True))

        frame = risk_coverage.add_joint_confidence(
            outer.sort_values(ID_COLUMN, kind="mergesort").reset_index(drop=True))
        frames_by[setting] = frame
        curves_by[setting] = risk_coverage.method_curves(frame)
        primary = summary.set_index("gate").loc[gating.PRIMARY]
        gate_points[setting] = (float(primary["coverage"]), 1 - float(primary["accepted_accuracy"]))
        outer_by[setting], routes_by[setting] = outer, routes

        preds, audit = regression.two_branch(table, routes, setting,
                                             n_estimators=DEMO_REGRESSION_TREES)
        preds = regression.pooled_rf(table, preds, routes, setting,
                                     n_estimators=DEMO_REGRESSION_TREES)
        by_group, by_fold = regression.metric_tables(preds, setting)
        tables["regression_audit"].append(audit.assign(setting=setting))
        tables["regression_metrics"].append(by_group)
        tables["regression_fold_metrics"].append(by_fold)
        tables["regression_bootstrap"].append(regression.paired_bootstrap(
            preds, setting, setting_index=index, n_boot=args.n_boot))

    lower, upper = risk_coverage.shared_range(curves_by)
    aurc = risk_coverage.aurc_table(curves_by, lower, upper)
    tables["aurc"] = [aurc]
    tables["aurc_bootstrap"] = [risk_coverage.aurc_bootstrap(frames_by, lower, upper, aurc,
                                                             n_boot=args.n_boot)]
    tables["accuracy_bootstrap"] = [bootstrap.paired_accuracy_bootstrap(outer_by, routes_by,
                                                                        n_boot=args.n_boot)]
    tables["risk_coverage_points"] = [risk_coverage.curve_points(curves_by)]
    risk_coverage.plot_curves(curves_by, lower, upper, gate_points, out / "risk_coverage.png")

    for name, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_csv(out / f"{name}.csv", index=False)

    gates = pd.concat(tables["gate_summary"], ignore_index=True)
    show = gates[gates["gate"].eq(gating.PRIMARY)][["setting", "accepted", "patients",
                                                    "coverage", "accepted_accuracy"]]
    print("\nPrimary gate", gating.PRIMARY, "(synthetic data, simulated GPT votes):")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nshared coverage range for AURC: {lower:.3f}-{upper:.3f}")
    print(aurc.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {len(tables)} CSV tables and risk_coverage.png to {out}")
    print(f"elapsed {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
