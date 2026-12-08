"""Risk-coverage curves, AURC on a known shared range, and bootstrap truncation.

Every frame here is hand-built or drawn from a seeded random generator; no
patient records are read.

Truncation: a bootstrap replicate is "truncated" when its resampled curve
does not span the whole shared coverage range. The tests below check that the
code detects and counts this, and that it happens for structural reasons
(a large tied top-confidence group, or the agreement-restricted hybrid curve
ending at the agreement fraction), not only because the sample is small.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amblyopia_analysis import risk_coverage as rc  # noqa: E402
from amblyopia_analysis.schema import ID_COLUMN  # noqa: E402

CURVE_COLUMNS = ["threshold", "accepted", "coverage", "risk"]


def hand_frame():
    """Six patients. rf_conf ties: {SYN-1, SYN-2} at 0.9, {SYN-3..5} at 0.8, SYN-6 at 0.6.

    RF is right for SYN-1, 3, 4, 6. GPT agrees with RF only for SYN-1, 3, 4.
    """
    right = np.array([1, 0, 1, 1, 0, 1])
    agree = np.array([1, 0, 1, 1, 0, 0])
    y = np.ones(6, dtype=int)
    rf_pred = np.where(right == 1, y, 1 - y)
    return pd.DataFrame({ID_COLUMN: [f"SYN-{i}" for i in range(1, 7)],
                         "y_true": y,
                         "rf_conf": [0.9, 0.9, 0.8, 0.8, 0.8, 0.6],
                         "rf_pred": rf_pred,
                         "gpt_pred": np.where(agree == 1, rf_pred, 1 - rf_pred),
                         "gpt_conf": [0.7, 0.95, 0.85, 0.6, 0.9, 0.99]})


def curve(x, y):
    return pd.DataFrame({"coverage": np.asarray(x, float), "risk": np.asarray(y, float)})


def coarse_frame(n, seed):
    """Random frame with heavily tied confidences (six distinct values)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    frame = pd.DataFrame({ID_COLUMN: [f"SYN-{i:03d}" for i in range(n)], "y_true": y,
                          "rf_conf": rng.choice([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], n),
                          "gpt_conf": rng.choice([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], n)})
    frame["rf_pred"] = np.where(rng.random(n) < 0.75, y, 1 - y)
    frame["gpt_pred"] = np.where(rng.random(n) < 0.7, frame["rf_pred"], 1 - frame["rf_pred"])
    return rc.add_joint_confidence(frame)


def structured_frame(n, seed=0):
    """Synthetic cohort built so the shared range is exactly [0.2, 0.7].

    * RF gives confidence 1.0 to the first 20% of patients (one tied group),
      continuous values below 1.0 to the rest -> RF curve starts at 0.2.
    * GPT agrees with RF for exactly 70% of patients -> hybrid curve ends at 0.7.
    * Extra Trees and GPT confidences are continuous -> those curves start at 1/n.
    """
    assert n % 10 == 0
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    y = rng.integers(0, 2, n)
    rf_pred = np.where(rng.random(n) < 0.8, y, 1 - y)
    frame = pd.DataFrame({
        ID_COLUMN: [f"SYN-{k:05d}" for k in i], "y_true": y,
        "rf_conf": np.where(i < n // 5, 1.0, rng.uniform(0.5, 0.99, n)),
        "rf_pred": rf_pred,
        "extra_trees_conf": rng.uniform(0.5, 1.0, n),
        "extra_trees_pred": np.where(rng.random(n) < 0.8, y, 1 - y),
        "gpt_conf": rng.uniform(0.5, 1.0, n),
        "gpt_pred": np.where(i % 10 < 7, rf_pred, 1 - rf_pred)})
    return rc.add_joint_confidence(frame)


class CurveTest(unittest.TestCase):
    def test_joint_confidence_is_elementwise_minimum(self):
        d = rc.add_joint_confidence(hand_frame())
        self.assertTrue(np.array_equal(d["joint_conf"], np.minimum(d["rf_conf"], d["gpt_conf"])))

    def test_tied_confidences_are_accepted_as_one_group(self):
        c = rc.risk_curve(hand_frame(), "rf_conf", "rf_pred")
        self.assertEqual(c["threshold"].tolist(), [0.9, 0.8, 0.6])
        self.assertEqual(c["accepted"].tolist(), [2, 5, 6])
        np.testing.assert_allclose(c["coverage"], [2 / 6, 5 / 6, 1.0])
        np.testing.assert_allclose(c["risk"], [0.5, 0.4, 1 / 3])

    def test_curve_does_not_depend_on_row_order(self):
        d = hand_frame()
        shuffled = d.sample(frac=1, random_state=3)
        pd.testing.assert_frame_equal(rc.risk_curve(d, "rf_conf", "rf_pred"),
                                      rc.risk_curve(shuffled, "rf_conf", "rf_pred"))

    def test_agreement_curve_uses_all_patients_as_coverage_denominator(self):
        c = rc.risk_curve(hand_frame(), "rf_conf", "rf_pred", agreement=True)
        self.assertEqual(c["accepted"].tolist(), [1, 3])
        np.testing.assert_allclose(c["coverage"], [1 / 6, 3 / 6])
        np.testing.assert_allclose(c["risk"], [0.0, 0.0])

    def test_no_agreement_gives_empty_curve(self):
        d = hand_frame()
        d["gpt_pred"] = 1 - d["rf_pred"]
        c = rc.risk_curve(d, "rf_conf", "rf_pred", agreement=True)
        self.assertTrue(c.empty)
        self.assertEqual(list(c.columns), CURVE_COLUMNS)


class IntegrationTest(unittest.TestCase):
    def test_constant_risk(self):
        raw, norm = rc.area(curve([.2, .4, .6, .8, 1.0], [.3] * 5), 0.3, 0.9)
        self.assertAlmostEqual(raw, 0.18)
        self.assertAlmostEqual(norm, 0.3)

    def test_linear_risk(self):
        x = [.2, .4, .6, .8, 1.0]
        raw, norm = rc.area(curve(x, x), 0.3, 0.9)
        self.assertAlmostEqual(raw, 0.36)  # (0.9^2 - 0.3^2) / 2
        self.assertAlmostEqual(norm, 0.6)

    def test_piecewise_linear_between_knots(self):
        # y(0.3)=0.1, y(0.5)=0.3, y(0.8)=0.18 -> 0.2*0.2 + 0.3*0.24
        raw, norm = rc.area(curve([0.2, 0.5, 1.0], [0.0, 0.3, 0.1]), 0.3, 0.8)
        self.assertAlmostEqual(raw, 0.112)
        self.assertAlmostEqual(norm, 0.112 / 0.5)

    def test_range_ending_on_curve_points(self):
        raw, _ = rc.area(curve([0.2, 0.5, 1.0], [0.0, 0.3, 0.1]), 0.2, 1.0)
        self.assertAlmostEqual(raw, 0.3 * 0.15 + 0.5 * 0.2)

    def test_shared_range_is_intersection_over_settings_and_methods(self):
        curves = {"a": {"m1": curve([0.1, 0.5, 0.9], [0, 0, 0]),
                        "m2": curve([0.3, 0.6, 1.0], [0, 0, 0])},
                  "b": {"m1": curve([0.2, 0.7], [0, 0])}}
        lower, upper = rc.shared_range(curves)
        self.assertAlmostEqual(lower, 0.3)
        self.assertAlmostEqual(upper, 0.7)

    def test_shared_range_refuses_disjoint_curves(self):
        curves = {"a": {"m1": curve([0.1, 0.3], [0, 0]), "m2": curve([0.5, 0.9], [0, 0])}}
        with self.assertRaises(AssertionError):
            rc.shared_range(curves)

    def test_aurc_table_matches_area_on_shared_range(self):
        curves = {"a": {"m1": curve([0.1, 0.5, 0.9], [0.2, 0.1, 0.3]),
                        "m2": curve([0.3, 0.6, 1.0], [0.0, 0.2, 0.2])},
                  "b": {"m1": curve([0.2, 0.7], [0.4, 0.1])}}
        lower, upper = rc.shared_range(curves)
        table = rc.aurc_table(curves, lower, upper)
        self.assertEqual(len(table), 3)
        self.assertTrue(table["shared_min_coverage"].eq(lower).all())
        self.assertTrue(table["shared_max_coverage"].eq(upper).all())
        for _, row in table.iterrows():
            c = curves[row["setting"]][row["method"]]
            raw, norm = rc.area(c, lower, upper)
            self.assertAlmostEqual(row["raw_AURC_shared"], raw)
            self.assertAlmostEqual(row["normalized_AURC_shared"], norm)
            self.assertAlmostEqual(row["minimum_observed_coverage"], c["coverage"].min())
            self.assertAlmostEqual(row["maximum_observed_coverage"], c["coverage"].max())


class WeightedAreaTest(unittest.TestCase):
    """weighted_area on hand-picked weight vectors (weights follow the frame's row order)."""

    def setUp(self):
        self.d = hand_frame()
        self.rf = rc.curve_parts(self.d, "rf_conf", "rf_pred", False)
        self.agree = rc.curve_parts(self.d, "rf_conf", "rf_pred", True)

    def test_unit_weights_reproduce_the_point_estimate(self):
        c = rc.risk_curve(self.d, "rf_conf", "rf_pred")
        raw, norm, truncated = rc.weighted_area(*self.rf, np.ones(6), 0.4, 0.9)
        np.testing.assert_allclose((raw, norm), rc.area(c, 0.4, 0.9), rtol=0, atol=1e-12)
        self.assertFalse(truncated)

    def test_lower_end_truncated_when_top_tie_group_is_upweighted(self):
        # Top group {SYN-1, SYN-2} gets weight 3 > 2, so the curve starts at 0.5 > 2/6.
        raw, norm, truncated = rc.weighted_area(*self.rf, np.array([2., 1, 1, 1, 0, 1]), 2 / 6, 0.9)
        self.assertTrue(truncated)
        self.assertFalse(np.isnan(norm))
        # Top group down-weighted (1 < 2): the curve starts below the range, no truncation.
        _, _, truncated = rc.weighted_area(*self.rf, np.array([1., 0, 2, 1, 1, 1]), 2 / 6, 0.9)
        self.assertFalse(truncated)

    def test_upper_end_truncated_when_agreeing_patients_are_downweighted(self):
        # Agreeing patients SYN-1, 3, 4 get total weight 2 < 3: curve ends at 2/6 < 0.5.
        raw, norm, truncated = rc.weighted_area(*self.agree, np.array([1., 2, 1, 0, 1, 1]), 1 / 6, 0.5)
        self.assertTrue(truncated)
        self.assertAlmostEqual(raw, 0.0)  # every agreeing patient is right
        self.assertAlmostEqual(norm, 0.0)
        # Agreeing weight 4 > 3 and SYN-1 keeps weight 1: the range is fully spanned.
        _, _, truncated = rc.weighted_area(*self.agree, np.array([1., 0, 2, 1, 1, 1]), 1 / 6, 0.5)
        self.assertFalse(truncated)

    def test_undefined_replicates_return_nan(self):
        self.assertTrue(all(np.isnan(v) for v in rc.weighted_area(*self.rf, np.zeros(6), 0.4, 0.9)[:2]))
        self.assertTrue(rc.weighted_area(*self.rf, np.zeros(6), 0.4, 0.9)[2])
        # All weight on SYN-1: the curve is a single point at coverage 1.0, outside [0.4, 0.9].
        raw, norm, truncated = rc.weighted_area(*self.rf, np.array([6., 0, 0, 0, 0, 0]), 0.4, 0.9)
        self.assertTrue(np.isnan(raw) and np.isnan(norm) and truncated)

    def test_weights_equal_physically_duplicated_patients(self):
        """A weight vector must give the same curve as repeating each patient that many times."""
        d = coarse_frame(n=40, seed=7)
        rng = np.random.default_rng(11)
        lower, upper = 0.3, 0.7
        for agreement, score in ((False, "rf_conf"), (True, "joint_conf")):
            parts = rc.curve_parts(d, score, "rf_pred", agreement)
            for _ in range(40):
                w = rng.multinomial(len(d), np.full(len(d), 1 / len(d)))
                raw, norm, truncated = rc.weighted_area(*parts, w.astype(float), lower, upper)
                expanded = d.loc[d.index.repeat(w)].copy()
                expanded[ID_COLUMN] = [f"{c}#{j}" for c, j in
                                       zip(expanded[ID_COLUMN], expanded.groupby(ID_COLUMN).cumcount())]
                c = rc.risk_curve(expanded, score, "rf_pred", agreement)
                if c.empty:
                    self.assertTrue(np.isnan(norm) and truncated)
                    continue
                lo, hi = max(lower, c["coverage"].iloc[0]), min(upper, c["coverage"].iloc[-1])
                if hi <= lo:
                    self.assertTrue(np.isnan(norm) and truncated)
                    continue
                want_raw, _ = rc.area(c, lo, hi)
                self.assertAlmostEqual(raw, want_raw)
                self.assertAlmostEqual(norm, want_raw / (hi - lo))
                self.assertEqual(truncated, lo != lower or hi != upper)


class BootstrapTruncationTest(unittest.TestCase):
    """Truncation is detected, counted and explained at small and large n."""

    N_BOOT = 400
    SETTING = "synthetic"

    def run_bootstrap(self, n, lower=None, upper=None, seed=42):
        frame = structured_frame(n)
        curves = {self.SETTING: rc.method_curves(frame)}
        if lower is None:
            lower, upper = rc.shared_range(curves)
        point = rc.aurc_table(curves, lower, upper)
        boot = rc.aurc_bootstrap({self.SETTING: frame}, lower, upper, point, n_boot=self.N_BOOT, seed=seed)
        return frame, point, boot.set_index("quantity"), lower, upper

    def test_shared_range_is_known(self):
        for n in (200, 2000):
            frame = structured_frame(n)
            lower, upper = rc.shared_range({self.SETTING: rc.method_curves(frame)})
            self.assertAlmostEqual(lower, 0.2)
            self.assertAlmostEqual(upper, 0.7)

    def test_truncation_is_reported_and_does_not_vanish_at_large_n(self):
        for n in (200, 2000):
            with self.subTest(n=n):
                _, point, boot, _, _ = self.run_bootstrap(n)
                share = {m: boot.loc[f"normalized AURC: {m}", "replicates_with_truncated_shared_range"]
                         / self.N_BOOT for m in ("RF", "Extra Trees", rc.HYBRID)}
                # Ties at the top (RF) and the agreement cap (hybrid) truncate about half
                # of all replicates whatever the sample size.
                self.assertTrue(0.3 <= share["RF"] <= 0.7, share)
                self.assertTrue(0.3 <= share[rc.HYBRID] <= 0.7, share)
                self.assertEqual(share["Extra Trees"], 0)
                self.assertTrue(boot["replicates_undefined"].eq(0).all())
                self.assertTrue(boot["replicates"].eq(self.N_BOOT).all())
                self.assertTrue((boot["replicates_with_truncated_shared_range"] <= self.N_BOOT).all())
                est = point.set_index("method")["normalized_AURC_shared"]
                for m in ("RF", "Extra Trees", rc.HYBRID):
                    self.assertAlmostEqual(boot.loc[f"normalized AURC: {m}", "point_estimate"], est[m])

    def test_truncation_counts_match_the_mechanism(self):
        """RF: top tie group resampled above its size. Hybrid: agreeing weight below its size."""
        for n in (200, 2000):
            with self.subTest(n=n):
                frame, _, boot, _, _ = self.run_bootstrap(n)
                top = (frame["rf_conf"].eq(1.0)).to_numpy()
                agree = frame["rf_pred"].eq(frame["gpt_pred"]).to_numpy()
                rf_trunc = hybrid_trunc = 0
                for block in rc.multinomial_weights(n, self.N_BOOT, rc.SEED):
                    rf_trunc += int((block[:, top].sum(axis=1) > top.sum()).sum())
                    hybrid_trunc += int((block[:, agree].sum(axis=1) < agree.sum()).sum())
                self.assertEqual(boot.loc["normalized AURC: RF", "replicates_with_truncated_shared_range"],
                                 rf_trunc)
                self.assertEqual(boot.loc[f"normalized AURC: {rc.HYBRID}",
                                          "replicates_with_truncated_shared_range"], hybrid_trunc)

    def test_interior_range_has_no_truncation(self):
        for n in (200, 2000):
            with self.subTest(n=n):
                _, _, boot, _, _ = self.run_bootstrap(n, lower=0.35, upper=0.55)
                self.assertTrue(boot["replicates_with_truncated_shared_range"].eq(0).all())

    def test_difference_rows_bound_the_component_truncation(self):
        frame, _, boot, lower, upper = self.run_bootstrap(2000)
        parts = {name: rc.curve_parts(frame, score, pred, agree) for name, score, pred, agree in rc.METHODS}
        either = {pair: 0 for pair in rc.DIFFERENCES}
        for block in rc.multinomial_weights(len(frame), self.N_BOOT, rc.SEED):
            for w in block:
                flags = {m: rc.weighted_area(*p, w.astype(float), lower, upper)[2] for m, p in parts.items()}
                for a, b in rc.DIFFERENCES:
                    either[(a, b)] += int(flags[a] or flags[b])
        for a, b in rc.DIFFERENCES:
            row = boot.loc[f"normalized AURC difference: {a} - {b}"]
            reported = row["replicates_with_truncated_shared_range"]
            ta = boot.loc[f"normalized AURC: {a}", "replicates_with_truncated_shared_range"]
            tb = boot.loc[f"normalized AURC: {b}", "replicates_with_truncated_shared_range"]
            # Current behaviour: the larger of the two component counts. It is a lower
            # bound on replicates where either curve was truncated.
            self.assertEqual(reported, max(ta, tb))
            self.assertLessEqual(reported, either[(a, b)])
            self.assertLessEqual(either[(a, b)], self.N_BOOT)
            self.assertIn(row["CI_includes_zero"], (True, False))

    def test_bootstrap_is_seeded(self):
        _, _, first, _, _ = self.run_bootstrap(200, seed=5)
        _, _, second, _, _ = self.run_bootstrap(200, seed=5)
        pd.testing.assert_frame_equal(first, second)

    def test_settings_must_list_the_same_patients_in_order(self):
        frame = structured_frame(200)
        curves = {"a": rc.method_curves(frame), "b": rc.method_curves(frame)}
        lower, upper = rc.shared_range(curves)
        point = rc.aurc_table(curves, lower, upper)
        flipped = frame.iloc[::-1].reset_index(drop=True)
        with self.assertRaises(AssertionError):
            rc.aurc_bootstrap({"a": frame, "b": flipped}, lower, upper, point, n_boot=5)


if __name__ == "__main__":
    unittest.main()
