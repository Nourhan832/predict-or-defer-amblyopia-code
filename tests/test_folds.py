"""Patient-level separation of outer and inner cross-validation folds.

All data are invented by ``schema.synthetic_cohort``; no patient records are read.
"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amblyopia_analysis.folds import (INNER_SPLITS, OUTER_SPLITS,  # noqa: E402
                                      build_plans, check_plans)
from amblyopia_analysis.schema import ID_COLUMN, synthetic_cohort  # noqa: E402


class FoldSeparationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = synthetic_cohort(n=120, seed=0)
        cls.ids = set(cls.table[ID_COLUMN])
        cls.plans = build_plans(cls.table)
        cls.outer = [p for p in cls.plans if p["kind"] == "outer"]
        cls.inner = [p for p in cls.plans if p["kind"] == "inner"]
        cls.outer_test = {p["outer_fold"]: set(p["prediction_ids"]) for p in cls.outer}

    def test_plan_counts(self):
        self.assertEqual(len(self.outer), OUTER_SPLITS)
        self.assertEqual(len(self.inner), OUTER_SPLITS * INNER_SPLITS)

    def test_identifiers_are_unique_in_cohort(self):
        self.assertEqual(len(self.ids), len(self.table))

    def test_outer_test_sets_partition_cohort(self):
        seen = set()
        for fold, test in self.outer_test.items():
            self.assertFalse(seen & test, f"outer fold {fold} overlaps an earlier fold")
            seen |= test
        self.assertEqual(seen, self.ids)

    def test_outer_train_is_complement_of_outer_test(self):
        for p in self.outer:
            fit = set(p["fit_ids"])
            self.assertEqual(fit, self.ids - self.outer_test[p["outer_fold"]])

    def test_fit_and_held_disjoint_in_every_plan(self):
        for p in self.plans:
            fit, held = set(p["fit_ids"]), set(p["prediction_ids"])
            self.assertEqual(len(fit), len(p["fit_ids"]), "duplicate patient in fit set")
            self.assertEqual(len(held), len(p["prediction_ids"]), "duplicate patient in held set")
            self.assertFalse(fit & held, f"{p['kind']} plan {p['outer_fold']}/{p['inner_fold']} leaks")

    def test_inner_plans_never_touch_outer_test(self):
        for p in self.inner:
            used = set(p["fit_ids"]) | set(p["prediction_ids"])
            self.assertFalse(used & self.outer_test[p["outer_fold"]])

    def test_inner_held_sets_partition_outer_train(self):
        for fold, test in self.outer_test.items():
            held = [set(p["prediction_ids"]) for p in self.inner if p["outer_fold"] == fold]
            self.assertEqual(len(held), INNER_SPLITS)
            self.assertEqual(sum(map(len, held)), len(set().union(*held)))
            self.assertEqual(set().union(*held), self.ids - test)

    def test_plans_are_deterministic(self):
        again = build_plans(self.table)
        self.assertEqual(again, self.plans)

    # ---- the checker must catch injected leaks ---------------------------------
    def test_check_rejects_outer_test_patient_in_inner_fit(self):
        plans = copy.deepcopy(self.plans)
        victim = next(p for p in plans if p["kind"] == "inner")
        victim["fit_ids"].append(sorted(self.outer_test[victim["outer_fold"]])[0])
        with self.assertRaises(AssertionError):
            check_plans(plans, self.table)

    def test_check_rejects_held_patient_in_fit(self):
        plans = copy.deepcopy(self.plans)
        victim = plans[0]
        victim["fit_ids"].append(victim["prediction_ids"][0])
        with self.assertRaises(AssertionError):
            check_plans(plans, self.table)

    def test_check_rejects_overlapping_outer_tests(self):
        plans = copy.deepcopy(self.plans)
        plans[1]["prediction_ids"].append(plans[0]["prediction_ids"][0])
        with self.assertRaises(AssertionError):
            check_plans(plans, self.table)

    def test_check_rejects_missing_patient(self):
        plans = copy.deepcopy(self.plans)
        plans[0]["prediction_ids"].pop()
        with self.assertRaises(AssertionError):
            check_plans(plans, self.table)


if __name__ == "__main__":
    unittest.main()
