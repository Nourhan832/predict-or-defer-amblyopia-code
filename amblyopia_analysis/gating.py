"""Inner-fold confidence cutoffs and the predict-or-defer gates.

Cutoffs are chosen per (setting, outer fold, model) using only that outer
fold's inner-fold predictions: the smallest observed confidence value whose
accepted inner predictions reach 75% accuracy. If no value reaches 75%, the
value with the highest accuracy (then highest coverage, then lowest cutoff) is
used and the row is flagged ``fallback``.

A gate pairs RF with a partner model:
  agreement_one_trusted   accept when both predictions agree and at least one
                          model's confidence reaches its inner cutoff
  agreement_only_reference accept whenever the predictions agree
Accepted patients receive the RF prediction; the rest are deferred.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import ID_COLUMN

TARGET_ACCURACY = 0.75
MODELS = ("rf", "gpt", "extra_trees", "logistic_regression")
PARTNERS = ("gpt", "logistic_regression", "extra_trees")
RULES = ("agreement_one_trusted", "agreement_only_reference")
PRIMARY = "rf+gpt:agreement_one_trusted"
COMPARATORS = ("rf", "extra_trees")


def gate_name(partner: str, rule: str) -> str:
    return f"rf+{partner}:{rule}"


def choose_cutoff(inner: pd.DataFrame, model: str, target: float = TARGET_ACCURACY):
    """Return (cutoff, fallback, search table) for one model on inner predictions."""
    conf = inner[f"{model}_conf"]
    right = inner[f"{model}_pred"].eq(inner["y_true"])
    rows = []
    for t in np.sort(conf.unique()):
        accepted = conf.ge(t)
        rows.append(dict(cutoff=float(t), accepted=int(accepted.sum()), coverage=float(accepted.mean()),
                         accuracy=float(right[accepted].mean())))
    search = pd.DataFrame(rows)
    valid = search[search["accuracy"] >= target]
    fallback = valid.empty
    if fallback:
        selected = search.sort_values(["accuracy", "coverage", "cutoff"], ascending=[False, False, True]).iloc[0]
    else:
        selected = valid.sort_values("cutoff").iloc[0]
    return float(selected["cutoff"]), bool(fallback), search


def select_cutoffs(inner: pd.DataFrame, setting: str, models=MODELS):
    """Cutoff table (setting, outer_fold, model, cutoff, fallback, calibration_n) and search table."""
    rows, searches = [], []
    for fold, part in inner.groupby("outer_fold", sort=True):
        for model in models:
            cutoff, fallback, search = choose_cutoff(part, model)
            rows.append(dict(setting=setting, outer_fold=int(fold), model=model, cutoff=cutoff,
                             fallback=fallback, calibration_n=len(part)))
            searches.append(search.assign(setting=setting, outer_fold=int(fold), model=model))
    return pd.DataFrame(rows), pd.concat(searches, ignore_index=True)


def gate_masks(outer: pd.DataFrame, cutoffs: pd.DataFrame, partner: str) -> dict:
    """Boolean acceptance masks for both rules, aligned with ``outer``."""
    def cut(model):
        lookup = cutoffs[cutoffs["model"].eq(model)].set_index("outer_fold")["cutoff"]
        return outer["outer_fold"].map(lookup).to_numpy(float)

    agree = outer["rf_pred"].to_numpy() == outer[f"{partner}_pred"].to_numpy()
    trusted = (outer["rf_conf"].to_numpy() >= cut("rf")) | (outer[f"{partner}_conf"].to_numpy() >= cut(partner))
    return {"agreement_one_trusted": agree & trusted, "agreement_only_reference": agree}


def apply_gates(outer: pd.DataFrame, cutoffs: pd.DataFrame, setting: str,
                partners=PARTNERS, rules=RULES):
    """Return (summary, routes). ``routes`` has one row per patient and gate."""
    summary, routes = [], []
    y = outer["y_true"].to_numpy()
    rf_pred = outer["rf_pred"].to_numpy()
    for partner in partners:
        masks = gate_masks(outer, cutoffs, partner)
        for rule in rules:
            gate, mask = gate_name(partner, rule), masks[rule]
            correct = int((mask & (rf_pred == y)).sum())
            accepted = int(mask.sum())
            summary.append(dict(setting=setting, gate=gate, patients=len(outer), accepted=accepted,
                                correct=correct, coverage=accepted / len(outer),
                                accepted_accuracy=correct / accepted if accepted else np.nan))
            routes.append(pd.DataFrame({
                "setting": setting, "gate": gate, ID_COLUMN: outer[ID_COLUMN].to_numpy(),
                "outer_fold": outer["outer_fold"].to_numpy(), "y_true": y, "accepted": mask,
                "hybrid_prediction": np.where(mask, rf_pred, np.nan)}))
    return pd.DataFrame(summary), pd.concat(routes, ignore_index=True)


def top_k(outer: pd.DataFrame, model: str, k: int) -> pd.DataFrame:
    """The ``k`` most confident patients for ``model`` (ties broken by identifier)."""
    order = outer.sort_values([f"{model}_conf", ID_COLUMN], ascending=[False, True], kind="mergesort")
    return order.head(k)


def boundary_tie(outer: pd.DataFrame, model: str, k: int) -> bool:
    """True if the k-th and (k+1)-th confidence values are equal."""
    if k <= 0 or k >= len(outer):
        return False
    values = np.sort(outer[f"{model}_conf"].to_numpy())[::-1]
    return bool(values[k - 1] == values[k])


def matched_coverage(outer: pd.DataFrame, summary: pd.DataFrame, setting: str,
                     comparators=COMPARATORS) -> pd.DataFrame:
    """Compare each gate with a single model accepting the same number of patients."""
    rows = []
    n = len(outer)
    for _, gate in summary.iterrows():
        k = int(gate["accepted"])
        for comparator in comparators:
            chosen = top_k(outer, comparator, k)
            comp_correct = int(chosen[f"{comparator}_pred"].eq(chosen["y_true"]).sum())
            h_acc = gate["correct"] / k if k else np.nan
            c_acc = comp_correct / k if k else np.nan
            rows.append(dict(setting=setting, gate=gate["gate"], comparator=comparator, accepted_each=k,
                             coverage_each=k / n, hybrid_correct=int(gate["correct"]),
                             comparator_correct=comp_correct, hybrid_accuracy=h_acc,
                             comparator_accuracy=c_acc, hybrid_minus_comparator_pp=100 * (h_acc - c_acc),
                             tie_at_boundary=boundary_tie(outer, comparator, k)))
    return pd.DataFrame(rows)


def accuracy_by_vote_split(outer: pd.DataFrame, setting: str, n_votes: int = 5) -> pd.DataFrame:
    """Standalone GPT accuracy for each improved-vote count (0..n_votes)."""
    rows = []
    for votes in range(n_votes + 1):
        part = outer[outer["improved_votes"].eq(votes)]
        rows.append(dict(setting=setting, improved_votes=votes, patients=len(part),
                         correct=int(part["gpt_pred"].eq(part["y_true"]).sum()),
                         accuracy=part["gpt_pred"].eq(part["y_true"]).mean() if len(part) else np.nan))
    return pd.DataFrame(rows)
