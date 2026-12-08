"""Few-shot examples stay inside the training split; prompt and vote handling.

All data are invented by ``schema.synthetic_cohort`` and votes come from
``gpt.simulated_ask``; no patient records are read and no API is called.
"""
import copy
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amblyopia_analysis import gpt  # noqa: E402
from amblyopia_analysis.folds import build_plans  # noqa: E402
from amblyopia_analysis.schema import ID_COLUMN, SETTINGS, synthetic_cohort  # noqa: E402

LABELS = {1: "improved", 0: "no_change"}

# Exact pattern saved in the study's manifest_INTERNAL.json (parser_regex),
# extracted by prepare_gpt_dry_run_255.py; the surviving
# run_gpt_revision_pilot.py::parse_response uses re.IGNORECASE and search.
# Only synthetic reply strings below are used. No study files are needed.
STUDY_LABEL_RE = re.compile(
    r"label=(improved|no_change)\s*;\s*prob=([0-9]*\.?[0-9]+)\s*;\s*reasoning=(.*)", re.I)


class FewShotSplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = synthetic_cohort(n=120, seed=0)
        cls.indexed = cls.table.set_index(ID_COLUMN)
        cls.plans = build_plans(cls.table)
        cls.by_key = {(p["kind"], p["outer_fold"], p["inner_fold"]): p for p in cls.plans}
        cls.outer_test = {p["outer_fold"]: set(p["prediction_ids"])
                          for p in cls.plans if p["kind"] == "outer"}
        cls.tasks = {s: gpt.build_tasks(cls.table, cls.plans, s, n_votes=2) for s in SETTINGS}

    def _plan(self, task):
        return self.by_key[(task["kind"], task["outer_fold"], task["inner_fold"])]

    def test_one_task_per_held_patient_and_vote(self):
        expected = 2 * sum(len(p["prediction_ids"]) for p in self.plans)
        for setting, tasks in self.tasks.items():
            self.assertEqual(len(tasks), expected, setting)

    def test_examples_come_only_from_the_plan_fit_ids(self):
        for setting, tasks in self.tasks.items():
            for t in tasks:
                plan, ids = self._plan(t), set(t["example_ids"])
                self.assertTrue(ids <= set(plan["fit_ids"]), f"{setting}: example outside fit split")
                self.assertFalse(ids & set(plan["prediction_ids"]), f"{setting}: held patient used as example")
                self.assertFalse(ids & self.outer_test[t["outer_fold"]],
                                 f"{setting}: outer-test patient used as example")
                self.assertNotIn(t[ID_COLUMN], ids, f"{setting}: target is its own example")

    def test_three_examples_per_class_without_repeats(self):
        for tasks in self.tasks.values():
            for t in tasks:
                ids = t["example_ids"]
                self.assertEqual(len(ids), 2 * gpt.EXAMPLES_PER_CLASS)
                self.assertEqual(len(set(ids)), len(ids))
                labels = self.indexed.loc[ids, "y_true"].astype(int).tolist()
                self.assertEqual(sum(labels), gpt.EXAMPLES_PER_CLASS)

    def test_prompt_text_matches_recorded_examples_and_target(self):
        """The example IDs are not just metadata: the prompt shows exactly those cases."""
        for setting, tasks in self.tasks.items():
            for t in tasks[::25]:
                head, tail = t["prompt"].split(gpt.TARGET_MARKER, 1)
                for code in t["example_ids"]:
                    row = self.indexed.loc[code]
                    shot = f"Case: {gpt.vignette(row, setting)}\nOutcome: {LABELS[int(row['y_true'])]}"
                    self.assertIn(shot, head)
                target = gpt.vignette(self.indexed.loc[t[ID_COLUMN]], setting)
                self.assertIn(f"Case: {target}\n", tail)
                self.assertNotIn("Outcome:", tail)

    def test_no_outcome_or_treatment_leak_in_prompts(self):
        for setting, tasks in self.tasks.items():
            for t in tasks:
                gpt.check_prompt(t["prompt"], setting)
                for word in gpt.FORBIDDEN_IN_PROMPT:
                    self.assertNotIn(word, t["prompt"])
                if setting == "baseline_only":
                    low = t["prompt"].lower()
                    self.assertNotIn("patch", low)
                    self.assertNotIn("month", low)

    def test_task_sampling_is_deterministic(self):
        again = gpt.build_tasks(self.table, self.plans, "baseline_only", n_votes=2)
        self.assertEqual(again, self.tasks["baseline_only"])

    def test_build_tasks_refuses_plan_whose_fit_overlaps_outer_test(self):
        plans = copy.deepcopy(self.plans)
        victim = next(p for p in plans if p["kind"] == "inner")
        # Make the fit pool consist only of that outer fold's test patients.
        victim["fit_ids"] = sorted(self.outer_test[victim["outer_fold"]])
        with self.assertRaises(AssertionError):
            gpt.build_tasks(self.table, plans, "treatment_informed", n_votes=1)


class PromptCheckTest(unittest.TestCase):
    def test_check_prompt_rejects_outcome_after_target(self):
        prompt = gpt.synthetic_prompt("treatment_informed")
        examples, target = gpt.synthetic_examples("treatment_informed")
        leaky = gpt.user_prompt(examples[:-1], target + "\nOutcome: improved")
        with self.assertRaises(AssertionError):
            gpt.check_prompt(leaky, "treatment_informed")
        gpt.check_prompt(prompt, "treatment_informed")  # the clean prompt still passes

    def test_check_prompt_rejects_treatment_text_in_baseline_only(self):
        examples, target = gpt.synthetic_examples("baseline_only")
        leaky = gpt.user_prompt(examples, target + " " + gpt.TREATMENT_SENTENCE + "3.00 months.")
        with self.assertRaises(AssertionError):
            gpt.check_prompt(leaky, "baseline_only")

    def test_check_prompt_rejects_forbidden_column_name(self):
        examples, target = gpt.synthetic_examples("treatment_informed")
        leaky = gpt.user_prompt(examples, target + " " + gpt.FORBIDDEN_IN_PROMPT[0])
        with self.assertRaises(AssertionError):
            gpt.check_prompt(leaky, "treatment_informed")

    def test_synthetic_prompt_is_deterministic_and_clean(self):
        for setting in SETTINGS:
            first, second = gpt.synthetic_prompt(setting), gpt.synthetic_prompt(setting)
            self.assertEqual(first, second)
            gpt.check_prompt(first, setting)
            examples, target = gpt.synthetic_examples(setting)
            self.assertEqual(sorted(label for label, _ in examples),
                             ["improved"] * 3 + ["no_change"] * 3)
            self.assertNotIn(target, [text for _, text in examples])


class VoteHandlingTest(unittest.TestCase):
    def test_submit_refuses_without_explicit_network_opt_in(self):
        with self.assertRaises(RuntimeError):
            gpt.submit("any prompt")

    def test_parse_label(self):
        self.assertEqual(gpt.parse_label("label=improved; prob=0.8; reasoning=x"), "improved")
        self.assertEqual(gpt.parse_label("LABEL = No_Change ; prob = .3"), "no_change")
        self.assertIsNone(gpt.parse_label("I think it improved"))
        self.assertIsNone(gpt.parse_label(None))

    def test_confirmed_formats_against_surviving_study_parser(self):
        cases = [
            ("label=improved; prob=0.8; reasoning=synthetic", "improved", "improved"),
            ("LABEL=NO_CHANGE; prob=.3; reasoning=synthetic", "no_change", "no_change"),
            ("prefix label=improved; prob=0.8; reasoning=synthetic suffix", "improved", "improved"),
            ("label=improved; prob=0.8", None, "improved"),
            ("label = improved; prob = 0.8; reasoning=synthetic", None, "improved"),
            ("label=improved; prob=+0.8; reasoning=synthetic", None, "improved"),
            ("label=no_change; prob=-0.2; reasoning=synthetic", None, "no_change"),
            ("label=improved; prob=0.8junk; reasoning=synthetic", None, "improved"),
            ("label=improved; prob=1e-1; reasoning=synthetic", None, "improved"),
            ("label=improved; prob=1.8; reasoning=synthetic", "improved", "improved"),
            ("label=other; prob=0.8; reasoning=synthetic", None, None),
            ("label=improved; reasoning=synthetic", None, None),
            ("label=improved; prob=unknown; reasoning=synthetic", None, None),
        ]
        for reply, study_expected, released_expected in cases:
            with self.subTest(reply=reply):
                match = STUDY_LABEL_RE.search(reply.strip())
                study = match.group(1).lower() if match else None
                self.assertEqual(study, study_expected)
                self.assertEqual(gpt.parse_label(reply), released_expected)

    def test_aggregate_laplace_share(self):
        r = gpt.aggregate(["improved"] * 3 + ["no_change"] * 2)
        self.assertAlmostEqual(r["p_improved"], 4 / 7)
        self.assertEqual(r["yhat"], 1)
        self.assertAlmostEqual(r["conf"], 4 / 7)

    def test_confidence_exactly_equal_for_all_mirrored_five_vote_splits(self):
        for improved in range(6):
            with self.subTest(improved=improved):
                labels = ["improved"] * improved + ["no_change"] * (5 - improved)
                mirror = ["improved"] * (5 - improved) + ["no_change"] * improved
                result, mirrored = gpt.aggregate(labels), gpt.aggregate(mirror)
                self.assertEqual(result["conf"], mirrored["conf"])
                self.assertEqual(result["conf"], (max(improved, 5 - improved) + 1) / 7)
                self.assertEqual(result["yhat"], int(improved >= 3))

    def test_aggregate_rejects_any_count_other_than_five(self):
        for n in (0, 1, 2, 3, 4, 6):
            with self.subTest(n=n), self.assertRaises(gpt.IncompleteVotesError):
                gpt.aggregate(["improved"] * n)

    def test_aggregate_rejects_unparsed_labels(self):
        with self.assertRaises(ValueError):
            gpt.aggregate(["improved"] * 4 + ["unparsed"])

    def test_collect_votes_retries_invalid_replies_and_stops_at_cap(self):
        replies = iter(["garbage", "label=improved; prob=0.6", "nope", "label=no_change; prob=0.4"])
        labels = gpt.collect_votes(["p1", "p2"], lambda _p: next(replies), n_votes=2, max_attempts=6)
        self.assertEqual(labels, ["improved", "no_change"])
        with self.assertRaises(gpt.IncompleteVotesError) as caught:
            gpt.collect_votes(["p1", "p2", "p3"], lambda _p: "garbage", n_votes=3, max_attempts=4)
        self.assertEqual((caught.exception.valid_votes, caught.exception.attempts), (0, 4))

    def _tasks(self):
        return [dict(kind="outer", outer_fold=1, inner_fold=0, Code="SYN-ONLY", vote=i,
                     prompt=f"invented prompt {i}") for i in range(1, 6)]

    def test_zero_valid_votes_fail_after_fifteen_attempts(self):
        calls = []
        def ask(prompt):
            calls.append(prompt)
            return "unparseable"
        with self.assertRaisesRegex(gpt.IncompleteVotesError, "0/5 valid votes after 15 attempts; no prediction emitted"):
            gpt.run_tasks(self._tasks(), ask)
        self.assertEqual(len(calls), 15)

    def test_partial_votes_fail_without_processing_next_patient(self):
        tasks = self._tasks() + [dict(t, Code="SYN-NEXT", prompt="must not be processed") for t in self._tasks()]
        calls = []
        def ask(prompt):
            calls.append(prompt)
            return "label=improved; prob=0.8" if len(calls) == 1 else "unparseable"
        with self.assertRaisesRegex(gpt.IncompleteVotesError, "1/5 valid votes after 15 attempts; no prediction emitted"):
            gpt.run_tasks(tasks, ask)
        self.assertEqual(len(calls), 15)
        self.assertNotIn("must not be processed", calls)

    def test_retry_recovery_emits_only_a_complete_five_vote_prediction(self):
        replies = iter(["unparseable", "label=improved; prob=0.8", "unparseable",
                        "label=no_change; prob=0.2", "label=improved; prob=0.8",
                        "label=improved; prob=0.8", "label=no_change; prob=0.2"])
        calls = []
        def ask(prompt):
            calls.append(prompt)
            return next(replies)
        votes = gpt.run_tasks(self._tasks(), ask)
        self.assertEqual(len(calls), 7)
        self.assertEqual(len(votes), 1)
        self.assertEqual(votes.iloc[0]["valid_votes"], 5)
        self.assertEqual(votes.iloc[0]["improved_votes"], 3)
        self.assertEqual(votes.iloc[0]["gpt_conf"], 4 / 7)

    def test_prediction_runner_rejects_non_five_vote_configuration(self):
        with self.assertRaisesRegex(ValueError, "exactly five"):
            gpt.run_tasks(self._tasks(), lambda _: "unused", n_votes=3)

    def test_run_tasks_with_simulated_votes(self):
        table = synthetic_cohort(n=60, seed=1)
        plans = [p for p in build_plans(table) if p["kind"] == "outer"]
        tasks = gpt.build_tasks(table, plans, "baseline_only")
        votes = gpt.run_tasks(tasks, gpt.simulated_ask(table, seed=1))
        self.assertEqual(len(votes), len(table))
        self.assertTrue(votes["valid_votes"].eq(5).all())
        self.assertTrue((votes["improved_votes"] + votes["non_improved_votes"]).eq(5).all())
        self.assertTrue(votes["gpt_conf"].between(0.5, 1).all())
        self.assertTrue(votes["gpt_pred"].eq((votes["gpt_prob"] >= 0.5).astype(int)).all())


if __name__ == "__main__":
    unittest.main()
