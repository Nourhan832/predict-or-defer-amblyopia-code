"""End-to-end smoke test: run_demo.main on synthetic data with simulated GPT votes.

Checks that the pipeline runs offline and writes the expected tables with
sane structure. It deliberately does not check the demo's accuracy numbers.
Any attempt to open a network connection (socket level, urllib, or
gpt.submit) is recorded and fails the test.
"""
from __future__ import annotations

import contextlib
import io
import socket
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

import run_demo  # noqa: E402
from amblyopia_analysis import gating, gpt, risk_coverage  # noqa: E402
from amblyopia_analysis.schema import SETTINGS  # noqa: E402

N_PATIENTS = 120
N_BOOT = 10

EXPECTED_CSVS = {
    "cutoffs", "gate_summary", "matched_coverage", "gpt_vote_split", "model_metrics",
    "regression_audit", "regression_metrics", "regression_fold_metrics", "regression_bootstrap",
    "aurc", "aurc_bootstrap", "accuracy_bootstrap", "risk_coverage_points",
}
METHOD_NAMES = [m[0] for m in risk_coverage.METHODS]


class NetworkAttempt(AssertionError):
    pass


class RunDemoSmokeTest(unittest.TestCase):
    """Runs the demo once for the whole class; each test checks one output."""

    @classmethod
    def setUpClass(cls):
        cls.attempts = []
        originals = {
            "connect": socket.socket.connect,
            "connect_ex": socket.socket.connect_ex,
            "create_connection": socket.create_connection,
            "getaddrinfo": socket.getaddrinfo,
            "urlopen": urllib.request.urlopen,
            "submit": gpt.submit,
        }

        def blocker(name):
            def block(*args, **kwargs):
                cls.attempts.append((name, args[1:2] if name.startswith("connect") else args[:1]))
                raise NetworkAttempt(f"network call attempted during smoke test: {name}")
            return block

        socket.socket.connect = blocker("connect")
        socket.socket.connect_ex = blocker("connect_ex")
        socket.create_connection = blocker("create_connection")
        socket.getaddrinfo = blocker("getaddrinfo")
        urllib.request.urlopen = blocker("urlopen")
        gpt.submit = blocker("gpt.submit")

        cls._tmp = tempfile.TemporaryDirectory(prefix="amblyopia_smoke_")
        cls.out = Path(cls._tmp.name)
        # kept in a dict: a function stored as a class attribute would come back as
        # a fresh bound method on every self.<name> access, defeating assertIs
        cls.urlopen = {"before_main": urllib.request.urlopen}
        stdout = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout):
                cls.code = run_demo.main(["--out", str(cls.out), "--n", str(N_PATIENTS),
                                          "--seed", "0", "--n-boot", str(N_BOOT)])
            # captured before this test's own cleanup below can hide a leak
            cls.urlopen["after_main"] = urllib.request.urlopen
        finally:
            # undo this test's own network guards
            socket.socket.connect = originals["connect"]
            socket.socket.connect_ex = originals["connect_ex"]
            socket.create_connection = originals["create_connection"]
            socket.getaddrinfo = originals["getaddrinfo"]
            urllib.request.urlopen = originals["urlopen"]
            gpt.submit = originals["submit"]
        cls.stdout = stdout.getvalue()
        cls.tables = {name: pd.read_csv(cls.out / f"{name}.csv")
                      for name in EXPECTED_CSVS if (cls.out / f"{name}.csv").exists()}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # ------------------------------------------------------------------ run itself
    def test_no_network_attempted(self):
        self.assertEqual(self.attempts, [])

    def test_main_restores_urlopen_on_return(self):
        # main() itself must put back whatever urlopen was before it ran
        self.assertIs(self.urlopen["after_main"], self.urlopen["before_main"])
        self.assertIsNot(self.urlopen["after_main"], run_demo._no_network)

    def test_main_restores_urlopen_when_demo_raises(self):
        sentinel = object()
        seen_during_run = []

        def failing_cohort(*_args, **_kwargs):
            seen_during_run.append(urllib.request.urlopen)
            raise RuntimeError("simulated failure inside the demo")

        original = urllib.request.urlopen
        urllib.request.urlopen = sentinel
        try:
            with tempfile.TemporaryDirectory(prefix="amblyopia_smoke_fail_") as tmp, \
                    mock.patch.object(run_demo, "synthetic_cohort", failing_cohort), \
                    self.assertRaisesRegex(RuntimeError, "simulated failure"):
                run_demo.main(["--out", tmp, "--n", "20", "--n-boot", "1"])
            restored = urllib.request.urlopen
        finally:
            urllib.request.urlopen = original
        self.assertEqual(seen_during_run, [run_demo._no_network])  # disabled while running
        self.assertIs(restored, sentinel)  # and put back by main() after the exception

    def test_test_network_guards_restored(self):
        self.assertIsNot(urllib.request.urlopen, run_demo._no_network)
        self.assertEqual(getattr(gpt.submit, "__name__", ""), "submit")

    def test_exit_code_and_output_files(self):
        self.assertEqual(self.code, 0)
        names = {p.name for p in self.out.iterdir()}
        self.assertEqual(names, {f"{n}.csv" for n in EXPECTED_CSVS} | {"risk_coverage.png"})
        png = (self.out / "risk_coverage.png").read_bytes()
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        for name, t in self.tables.items():
            self.assertGreater(len(t), 0, name)

    def test_stdout_mentions_synthetic_and_primary_gate(self):
        self.assertIn(f"synthetic cohort: {N_PATIENTS} patients", self.stdout)
        self.assertIn(gating.PRIMARY, self.stdout)
        self.assertIn("shared coverage range for AURC", self.stdout)

    # ------------------------------------------------------------------ table structure
    def test_every_table_covers_both_settings(self):
        for name in EXPECTED_CSVS:
            self.assertEqual(set(self.tables[name]["setting"]), set(SETTINGS), name)

    def test_gate_summary(self):
        g = self.tables["gate_summary"]
        self.assertTrue({"setting", "gate", "patients", "accepted", "correct", "coverage",
                         "accepted_accuracy"} <= set(g.columns))
        self.assertTrue((g["patients"] == N_PATIENTS).all())
        self.assertTrue((g["accepted"] <= g["patients"]).all())
        self.assertTrue((g["correct"] <= g["accepted"]).all())
        self.assertTrue(g["coverage"].between(0, 1).all())
        primary = g[g["gate"].eq(gating.PRIMARY)]
        self.assertEqual(sorted(primary["setting"]), sorted(SETTINGS))

    def test_aurc_table(self):
        a = self.tables["aurc"]
        self.assertEqual(list(a.columns), [
            "setting", "method", "shared_min_coverage", "shared_max_coverage", "raw_AURC_shared",
            "normalized_AURC_shared", "minimum_observed_coverage", "maximum_observed_coverage"])
        self.assertEqual(len(a), len(SETTINGS) * len(METHOD_NAMES))
        self.assertEqual({(s, m) for s, m in zip(a["setting"], a["method"])},
                         {(s, m) for s in SETTINGS for m in METHOD_NAMES})
        # one shared range for every row, inside every curve's observed range
        self.assertEqual(a["shared_min_coverage"].nunique(), 1)
        self.assertEqual(a["shared_max_coverage"].nunique(), 1)
        lower, upper = a["shared_min_coverage"].iloc[0], a["shared_max_coverage"].iloc[0]
        self.assertTrue(0 < lower < upper <= 1)
        self.assertTrue((a["minimum_observed_coverage"] <= lower + 1e-12).all())
        self.assertTrue((a["maximum_observed_coverage"] >= upper - 1e-12).all())
        self.assertTrue(a["normalized_AURC_shared"].between(0, 1).all())
        self.assertTrue((a["raw_AURC_shared"] - a["normalized_AURC_shared"] * (upper - lower)).abs().max()
                        < 1e-12)

    def test_aurc_bootstrap_table(self):
        b = self.tables["aurc_bootstrap"]
        self.assertTrue({"setting", "quantity", "point_estimate", "CI95_lower", "CI95_upper", "replicates",
                         "replicates_with_truncated_shared_range", "replicates_undefined",
                         "CI_includes_zero"} <= set(b.columns))
        expected = {f"normalized AURC: {m}" for m in METHOD_NAMES} | {
            f"normalized AURC difference: {x} - {y}" for x, y in risk_coverage.DIFFERENCES}
        for s in SETTINGS:
            self.assertEqual(set(b.loc[b["setting"].eq(s), "quantity"]), expected)
        self.assertTrue((b["replicates"] == N_BOOT).all())
        self.assertTrue(b["replicates_with_truncated_shared_range"].between(0, N_BOOT).all())
        self.assertTrue(b["replicates_undefined"].between(0, N_BOOT).all())
        self.assertTrue((b["CI95_lower"] <= b["CI95_upper"]).all())
        diff = b["quantity"].str.startswith("normalized AURC difference")
        self.assertTrue(b.loc[diff, "CI_includes_zero"].notna().all())
        self.assertTrue(b.loc[~diff, "CI_includes_zero"].isna().all())
        # point estimates match the AURC table
        a = self.tables["aurc"].set_index(["setting", "method"])["normalized_AURC_shared"]
        for _, row in b[~diff].iterrows():
            method = row["quantity"].removeprefix("normalized AURC: ")
            self.assertAlmostEqual(row["point_estimate"], a[(row["setting"], method)], places=12)

    def test_risk_coverage_points(self):
        p = self.tables["risk_coverage_points"]
        self.assertEqual(list(p.columns), ["threshold", "accepted", "coverage", "risk", "setting", "method"])
        self.assertTrue(p["coverage"].between(0, 1).all())
        self.assertTrue(p["risk"].between(0, 1).all())
        for (s, m), c in p.groupby(["setting", "method"], sort=False):
            self.assertIn(m, METHOD_NAMES)
            self.assertTrue(c["accepted"].is_monotonic_increasing and c["accepted"].is_unique, (s, m))
            self.assertTrue((c["threshold"].diff().dropna() < 0).all(), (s, m))
            if m != risk_coverage.HYBRID:
                self.assertEqual(c["accepted"].iloc[-1], N_PATIENTS, (s, m))

    def test_bootstrap_tables_use_requested_replicates(self):
        self.assertTrue((self.tables["accuracy_bootstrap"]["bootstrap_replicates"] == N_BOOT).all())
        self.assertTrue((self.tables["regression_bootstrap"]["bootstrap_replicates"] == N_BOOT).all())

    def test_model_metrics_and_vote_split(self):
        m = self.tables["model_metrics"]
        self.assertIn("gpt", set(m["model"]))
        self.assertTrue((m["n"] == N_PATIENTS).all())
        self.assertTrue((m[["tn", "fp", "fn", "tp"]].sum(axis=1) == N_PATIENTS).all())
        for col in ("accuracy", "balanced_accuracy", "roc_auc"):
            self.assertTrue(m[col].dropna().between(0, 1).all(), col)
        v = self.tables["gpt_vote_split"]
        for s in SETTINGS:
            self.assertEqual(v.loc[v["setting"].eq(s), "patients"].sum(), N_PATIENTS, s)
        self.assertTrue((v["correct"] <= v["patients"]).all())


if __name__ == "__main__":
    unittest.main()
