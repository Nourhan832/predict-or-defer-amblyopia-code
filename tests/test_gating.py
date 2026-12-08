"""Cutoff selection, predict-or-defer gate logic and the matched-coverage comparison.

Every frame here is hand-built or drawn from a seeded random generator; no
patient records are read.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amblyopia_analysis import gating, gpt  # noqa: E402
from amblyopia_analysis.schema import ID_COLUMN  # noqa: E402

MODEL_NAMES = ("rf", "gpt", "extra_trees", "logistic_regression")


def random_outer(n=60, seed=0, folds=5):
    """Synthetic outer-fold predictions with deliberately coarse (tied) confidences."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({ID_COLUMN: [f"SYN-{i:03d}" for i in range(1, n + 1)],
                          "outer_fold": np.arange(n) % folds + 1,
                          "y_true": rng.integers(0, 2, n)})
    for model in MODEL_NAMES:
        frame[f"{model}_pred"] = rng.integers(0, 2, n)
        frame[f"{model}_conf"] = rng.choice([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], n)
    frame["improved_votes"] = rng.integers(0, 6, n)
    return frame


def cutoff_table(values):
    """values: {(model, fold): cutoff}"""
    return pd.DataFrame([dict(model=m, outer_fold=f, cutoff=c) for (m, f), c in values.items()])


class CutoffSelectionTest(unittest.TestCase):
    def test_mirrored_unanimous_votes_cannot_create_a_spurious_cutoff(self):
        # Before the fix, no_change confidence was one ULP higher. A cutoff
        # could retain only the two correct no_change predictions and falsely
        # reach 75%, despite equal integer vote consistency for every row.
        confidences = [gpt.aggregate([label] * 5)["conf"]
                       for label in ["no_change", "no_change", "improved", "improved"]]
        inner = pd.DataFrame({"y_true": [0, 0, 0, 0], "gpt_pred": [0, 0, 1, 1],
                              "gpt_conf": confidences})
        cutoff, fallback, search = gating.choose_cutoff(inner, "gpt")
        self.assertEqual(cutoff, 6 / 7)
        self.assertTrue(fallback)
        self.assertEqual(len(search), 1)
        self.assertEqual(int(search.iloc[0]["accepted"]), 4)
        self.assertEqual(search.iloc[0]["accuracy"], 0.5)

    def _inner(self, conf, right):
        y = np.ones(len(conf), dtype=int)
        return pd.DataFrame({"y_true": y, "rf_conf": conf,
                             "rf_pred": np.where(right, 1, 0)})

    def test_smallest_cutoff_meeting_target_is_chosen(self):
        # accuracy among conf >= t: 0.5 -> 3/5, 0.6 -> 3/4, 0.7 -> 3/3 ...
        inner = self._inner([0.5, 0.6, 0.7, 0.8, 0.9], [False, False, True, True, True])
        cutoff, fallback, search = gating.choose_cutoff(inner, "rf", target=0.75)
        self.assertEqual(cutoff, 0.6)
        self.assertFalse(fallback)
        self.assertEqual(search["accepted"].tolist(), [5, 4, 3, 2, 1])

    def test_fallback_when_no_cutoff_reaches_target(self):
        inner = self._inner([0.5, 0.6, 0.7, 0.8], [True, True, False, False])
        cutoff, fallback, search = gating.choose_cutoff(inner, "rf", target=0.75)
        self.assertTrue(fallback)
        best = search["accuracy"].max()
        self.assertLess(best, 0.75)
        # highest accuracy, then highest coverage among ties
        self.assertEqual(cutoff, search[search["accuracy"].eq(best)]["cutoff"].min())

    def test_cutoffs_are_chosen_per_outer_fold_from_inner_rows_only(self):
        good = self._inner([0.6, 0.7, 0.8], [True, True, True]).assign(outer_fold=1)
        mixed = self._inner([0.6, 0.7, 0.8], [False, False, True]).assign(outer_fold=2)
        inner = pd.concat([good, mixed], ignore_index=True)
        table, search = gating.select_cutoffs(inner, "baseline_only", models=("rf",))
        by_fold = table.set_index("outer_fold")
        self.assertEqual(by_fold.loc[1, "cutoff"], 0.6)
        self.assertEqual(by_fold.loc[2, "cutoff"], 0.8)
        self.assertEqual(by_fold["calibration_n"].tolist(), [3, 3])
        self.assertEqual(set(search["outer_fold"]), {1, 2})


class GateLogicTest(unittest.TestCase):
    """Six hand-worked patients across two folds with different cutoffs."""

    def setUp(self):
        rows = [  # Code, fold, y, rf_pred, rf_conf, gpt_pred, gpt_conf
            ("SYN-A", 1, 1, 1, 0.85, 1, 0.50),  # agree, RF trusted            -> accept, right
            ("SYN-B", 1, 0, 1, 0.70, 1, 0.75),  # agree, GPT trusted           -> accept, wrong
            ("SYN-C", 1, 0, 0, 0.70, 0, 0.60),  # agree, neither trusted       -> defer
            ("SYN-D", 2, 1, 1, 0.65, 0, 0.95),  # disagree (both trusted)      -> defer
            ("SYN-E", 2, 0, 0, 0.60, 0, 0.50),  # agree, RF exactly at cutoff  -> accept, right
            ("SYN-F", 2, 1, 1, 0.55, 1, 0.85),  # agree; trusted only under fold-1 cutoffs -> defer
        ]
        self.outer = pd.DataFrame(rows, columns=[ID_COLUMN, "outer_fold", "y_true", "rf_pred",
                                                 "rf_conf", "gpt_pred", "gpt_conf"])
        self.cutoffs = cutoff_table({("rf", 1): 0.80, ("gpt", 1): 0.70,
                                     ("rf", 2): 0.60, ("gpt", 2): 0.90})

    def test_masks_match_hand_worked_cases(self):
        masks = gating.gate_masks(self.outer, self.cutoffs, "gpt")
        self.assertEqual(masks["agreement_one_trusted"].tolist(), [True, True, False, False, True, False])
        self.assertEqual(masks["agreement_only_reference"].tolist(), [True, True, True, False, True, True])

    def test_summary_counts_and_routes(self):
        summary, routes = gating.apply_gates(self.outer, self.cutoffs, "treatment_informed",
                                             partners=("gpt",))
        s = summary.set_index("gate")
        primary = s.loc[gating.PRIMARY]
        self.assertEqual((primary["patients"], primary["accepted"], primary["correct"]), (6, 3, 2))
        self.assertAlmostEqual(primary["coverage"], 0.5)
        self.assertAlmostEqual(primary["accepted_accuracy"], 2 / 3)
        reference = s.loc[gating.gate_name("gpt", "agreement_only_reference")]
        self.assertEqual((reference["accepted"], reference["correct"]), (5, 4))

        r = routes[routes["gate"].eq(gating.PRIMARY)].set_index(ID_COLUMN)
        self.assertEqual(len(r), 6)
        self.assertTrue(r.loc[["SYN-C", "SYN-D", "SYN-F"], "hybrid_prediction"].isna().all())
        self.assertEqual(r.loc[["SYN-A", "SYN-B", "SYN-E"], "hybrid_prediction"].tolist(), [1, 1, 0])

    def test_no_accepted_patients_gives_nan_accuracy(self):
        cutoffs = cutoff_table({("rf", 1): 2.0, ("gpt", 1): 2.0, ("rf", 2): 2.0, ("gpt", 2): 2.0})
        summary, _ = gating.apply_gates(self.outer, cutoffs, "baseline_only", partners=("gpt",))
        primary = summary.set_index("gate").loc[gating.PRIMARY]
        self.assertEqual(primary["accepted"], 0)
        self.assertTrue(np.isnan(primary["accepted_accuracy"]))

    def test_gate_invariants_on_random_predictions(self):
        outer = random_outer(n=200, seed=3)
        cutoffs = cutoff_table({(m, f): 0.75 for m in MODEL_NAMES for f in range(1, 6)})
        summary, routes = gating.apply_gates(outer, cutoffs, "baseline_only")
        self.assertEqual(len(summary), len(gating.PARTNERS) * len(gating.RULES))
        self.assertEqual(len(routes), len(summary) * len(outer))
        for partner in gating.PARTNERS:
            masks = gating.gate_masks(outer, cutoffs, partner)
            gated, agree = masks["agreement_one_trusted"], masks["agreement_only_reference"]
            self.assertTrue((gated <= agree).all(), "gated set must be a subset of agreement")
            self.assertTrue((outer.loc[agree, "rf_pred"] == outer.loc[agree, f"{partner}_pred"]).all())
        for _, row in summary.iterrows():
            part = routes[routes["gate"].eq(row["gate"])]
            accepted = part[part["accepted"]]
            self.assertEqual(row["accepted"], len(accepted))
            self.assertEqual(row["correct"], int(accepted["hybrid_prediction"].eq(accepted["y_true"]).sum()))
            self.assertEqual(part["hybrid_prediction"].notna().sum(), row["accepted"])


class MatchedCoverageTest(unittest.TestCase):
    def setUp(self):
        self.outer = random_outer(n=60, seed=1)
        cutoffs = cutoff_table({(m, f): 0.8 for m in MODEL_NAMES for f in range(1, 6)})
        self.summary, _ = gating.apply_gates(self.outer, cutoffs, "baseline_only")
        self.table = gating.matched_coverage(self.outer, self.summary, "baseline_only")

    def test_comparator_accepts_exactly_as_many_patients_as_the_gate(self):
        gates = self.summary.set_index("gate")["accepted"]
        self.assertEqual(len(self.table), len(self.summary) * len(gating.COMPARATORS))
        for _, row in self.table.iterrows():
            k = int(gates[row["gate"]])
            self.assertEqual(row["accepted_each"], k)
            chosen = gating.top_k(self.outer, row["comparator"], k)
            self.assertEqual(len(chosen), k)
            self.assertEqual(chosen[ID_COLUMN].nunique(), k)
            self.assertAlmostEqual(row["coverage_each"], k / len(self.outer))
            right = int(chosen[f"{row['comparator']}_pred"].eq(chosen["y_true"]).sum())
            self.assertEqual(row["comparator_correct"], right)
            self.assertAlmostEqual(row["hybrid_minus_comparator_pp"],
                                   100 * (row["hybrid_accuracy"] - row["comparator_accuracy"]))

    def test_top_k_takes_most_confident_and_breaks_ties_by_identifier(self):
        k = 10
        chosen = gating.top_k(self.outer, "rf", k)
        rest = self.outer[~self.outer[ID_COLUMN].isin(chosen[ID_COLUMN])]
        self.assertGreaterEqual(chosen["rf_conf"].min(), rest["rf_conf"].max())
        edge = chosen["rf_conf"].min()
        tied_in, tied_out = chosen[chosen["rf_conf"].eq(edge)], rest[rest["rf_conf"].eq(edge)]
        if len(tied_out):
            self.assertLess(tied_in[ID_COLUMN].max(), tied_out[ID_COLUMN].min())
        # order of the input rows must not change the selection
        shuffled = self.outer.sample(frac=1, random_state=5)
        self.assertEqual(gating.top_k(shuffled, "rf", k)[ID_COLUMN].tolist(), chosen[ID_COLUMN].tolist())

    def test_boundary_tie_flag(self):
        frame = pd.DataFrame({ID_COLUMN: ["SYN-1", "SYN-2", "SYN-3", "SYN-4"],
                              "rf_conf": [0.9, 0.8, 0.8, 0.6]})
        self.assertTrue(gating.boundary_tie(frame, "rf", 2))    # 0.8 | 0.8
        self.assertFalse(gating.boundary_tie(frame, "rf", 1))   # 0.9 | 0.8
        self.assertFalse(gating.boundary_tie(frame, "rf", 3))   # 0.8 | 0.6
        self.assertFalse(gating.boundary_tie(frame, "rf", 0))
        self.assertFalse(gating.boundary_tie(frame, "rf", 4))

    def test_zero_accepted_gate_gives_nan_accuracies(self):
        summary = pd.DataFrame([dict(gate="rf+gpt:agreement_one_trusted", accepted=0, correct=0)])
        table = gating.matched_coverage(self.outer, summary, "baseline_only")
        self.assertTrue(table["accepted_each"].eq(0).all())
        self.assertTrue(table["hybrid_accuracy"].isna().all())
        self.assertTrue(table["comparator_accuracy"].isna().all())
        self.assertFalse(table["tie_at_boundary"].any())

    def test_vote_split_covers_every_patient(self):
        split = gating.accuracy_by_vote_split(self.outer, "baseline_only")
        self.assertEqual(split["improved_votes"].tolist(), list(range(6)))
        self.assertEqual(split["patients"].sum(), len(self.outer))


if __name__ == "__main__":
    unittest.main()
