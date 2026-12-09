# Predict-or-defer amblyopia: analysis code

![Animated illustration of the Predict or Defer workflow](assets/workflow-banner.svg)

This repository holds the publicly available analysis code for the 255-patient revision of the
predict-or-defer amblyopia study. It is a cleaned-up Python version of the original analysis:
predict-or-defer gating of a Random Forest (RF) with GPT votes, risk–coverage and AURC,
paired bootstraps, and final-vision regression on accepted patients.

**It ships no patient data and no GPT outputs.** All runnable examples use a synthetic cohort.

> **Important.** The demo uses **simulated GPT votes** and **reduced settings** (smaller
> forests, 200 bootstrap replicates instead of 50,000, 120 invented patients). Passing the
> demo or the tests shows that the code runs and is internally consistent. It **does not
> verify the manuscript's numerical results.** Those results came from the original scripts
> run on the restricted AUBMC records with real GPT votes (see
> [Differences from the original analysis scripts](#differences-from-the-original-analysis-scripts)).

---

## Contents

```
.
  README.md
  requirements.txt
  run_demo.py                 End-to-end run on a synthetic cohort (offline)
  amblyopia_analysis/
    __init__.py               Package version (1.0.0)
    schema.py                 Input columns, outcome label, table loading/validation, synthetic cohort
    folds.py                  Outer 5-fold and inner 4-fold stratified CV plans
    models.py                 RF, Logistic Regression, Extra Trees, optional CatBoost; classification metrics
    gpt.py                    Prompt building, 5-vote collection, reply parsing, vote confidence;
                              opt-in live API client; simulated voter for the demo
    gating.py                 Inner-fold cutoffs, gate rules, matched coverage, accuracy by vote split
    risk_coverage.py          Risk–coverage curves, shared-range AURC, AURC bootstrap, plot
    bootstrap.py              Paired accuracy bootstrap (gate vs coverage-matched comparators)
    regression.py             Two-branch and pooled-RF final-vision regression, metrics, MAE bootstrap
  tests/
    test_folds.py
    test_gating.py
    test_gpt_examples.py
    test_risk_coverage.py
    test_run_demo_smoke.py
```

## Installing dependencies

Python 3.11 or later. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` lists numpy, pandas, scikit-learn and matplotlib. CatBoost is optional and is
not needed for the demo or the tests. To use the CatBoost comparator, also run
`python -m pip install "catboost>=1.2"`.

Reading an Excel table with `schema.load_table` needs an extra package that pandas does not
install by itself: `python -m pip install "openpyxl>=3.1"` for `.xlsx` files, or
`python -m pip install xlrd` for legacy `.xls` files. CSV input, the demo and the tests do not
need either.

## Running the offline synthetic demo

From the repository root:

```bash
python run_demo.py --out demo_output
```

Options: `--out DIR` (default: a new temporary folder), `--n 120` (synthetic cohort size),
`--seed 0` (seed for the cohort and the simulated votes), `--n-boot 200` (bootstrap replicates).

The demo:

- builds a synthetic cohort with `schema.synthetic_cohort` (invented distributions);
- gets GPT votes from `gpt.simulated_ask`, which flips the synthetic label with probability
  0.3. **No language model is called.** `urllib.request.urlopen` is disabled while the demo runs;
- uses reduced model sizes (`fast=True`: RF 150 trees, Extra Trees 100), 100-tree regression
  forests, and `--n-boot` bootstrap replicates;
- does not fit CatBoost;
- runs both feature settings (`treatment_informed`, `baseline_only`).

It writes 13 CSV tables and one figure to `--out`:

| File | Contents |
|---|---|
| `cutoffs.csv` | Confidence cutoff chosen on inner folds, per model, outer fold and setting |
| `gate_summary.csv` | Accepted count, coverage and accepted accuracy for every gate |
| `matched_coverage.csv` | RF and Extra Trees accuracy on their top-k patients, with k set by each gate's accepted count |
| `gpt_vote_split.csv` | GPT accuracy by vote split (5–0, 4–1, 3–2) |
| `model_metrics.csv` | Accuracy, balanced accuracy, F1 (improved class and macro), ROC AUC and confusion counts for RF, LR, ET and GPT |
| `regression_audit.csv` | Per-fold training rows and branch sizes for the two-branch regressor |
| `regression_metrics.csv` | n, MAE, RMSE, R², median absolute error and route violations for two-branch, pooled RF and no-change, overall and by subgroup |
| `regression_fold_metrics.csv` | The same metrics per outer fold |
| `regression_bootstrap.csv` | Paired bootstrap of MAE differences |
| `aurc.csv` | Raw and normalized shared-range AURC for RF, Extra Trees and the hybrid joint confidence |
| `aurc_bootstrap.csv` | Bootstrap intervals for each AURC and each AURC difference (see the [field note](#aurc-bootstrap-csv-replicates_with_truncated_shared_range)) |
| `accuracy_bootstrap.csv` | Paired bootstrap of accuracy differences, primary gate vs coverage-matched RF and ET |
| `risk_coverage_points.csv` | Points of every risk–coverage curve |
| `risk_coverage.png` | Risk–coverage curves for both settings in one figure |

The numbers describe the synthetic cohort only. They are not comparable to the published
results.

## Running the tests

From the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests use only synthetic data and make no network calls. They cover fold construction,
cutoff selection and gate rules, prompt and few-shot example building, the risk–coverage and
AURC calculations (including the bootstrap), exact mirrored vote-confidence equality,
incomplete-vote failures, synthetic parser-format comparisons, and a smoke run of the whole demo
(120 patients, 10 bootstrap replicates). On a recent laptop the initial suite took about 45 seconds,
most of it in `test_run_demo_smoke.py`, and the demo with default options took about 40 seconds.

---

## Input schema (for use with real data)

There is **no command-line runner for real data**. `run_demo.py` shows the order in which the
package functions are called. To run on a real table, a user would call the same functions
on a table loaded with `schema.load_table` (CSV, or `.xlsx` with openpyxl installed; see
[Installing dependencies](#installing-dependencies)) and supply GPT votes through the
live client below.

Required columns (`schema.REQUIRED_COLUMNS`):

| Column | Use |
|---|---|
| `Code` | Patient identifier |
| `Amblyopic Eye logMAR Before` | Feature; baseline logMAR |
| `type_of_ref_hyperopia` | Feature, binary 0/1 |
| `cause_of_amblyopia_Strabismus` | Feature, binary 0/1 |
| `Age` | Feature (leading and trailing spaces are stripped from every column name, so `Age ` is read as `Age`) |
| `Amblyopic Eye Se Before` | Feature; spherical equivalent |
| `PatchingDurationCont` | Feature, **treatment-informed setting only** |
| `type_of_ref_myopia` | Feature, binary 0/1 |
| `Gender` | Feature, binary 0/1 |
| `Amblyopic LogMAR latest` | Final logMAR; regression target |

Outcome: a patient counts as *improved* (label 1) when baseline logMAR minus final logMAR is at
least 0.15. The `baseline_only` setting drops `PatchingDurationCont`.

Outer folds come from `StratifiedKFold(5, shuffle=True, random_state=42)`, and the inner folds
for outer fold *f* from `StratifiedKFold(4, shuffle=True, random_state=42 + f)`. **Fold
assignment depends on the row order of the input table.** The same patients in a different
order give different folds.

### Live GPT calls (opt-in)

`gpt.submit` calls the OpenAI Responses API (`gpt-4.1-mini`, temperature 0.2). It runs only
when the caller passes `allow_network=True` **and** the `OPENAI_API_KEY` environment variable
is set. The package never stores keys, prompts or replies. The demo and the tests never call it.

Each patient gets 5 valid votes (at most 15 attempts). Each vote's prompt has 3 + 3 few-shot
examples drawn from that fold's training patients only. GPT confidence is
(majority votes + 1) / (valid votes + 2), computed directly from integer vote counts so
mirrored five-vote splits have exactly equal confidence.

If attempts or supplied prompts are exhausted before five valid votes are obtained,
`IncompleteVotesError` stops prediction generation. No default label, partial prediction table,
or silently dropped patient is returned, and the next task is not processed. `aggregate` and
`run_tasks` require exactly five valid votes. `collect_votes` can collect another requested
count for low-level use but still raises on incomplete collection. Transport exceptions
propagate without automatic retry; uncertain requests require review before resubmission.

---

## Supported analysis steps and outputs

| Manuscript analysis | Package function(s) | Demo output |
|---|---|---|
| Outer/inner stratified CV plans | `folds.build_plans`, `folds.check_plans` | (internal) |
| RF, Logistic Regression and Extra Trees, refit per fold | `models.predict_plans`, `models.make_estimator` | `model_metrics.csv` |
| CatBoost comparator (outer folds only, 2000 iterations, no early stopping) | `models.make_estimator("catboost", …)` | **not in the demo**; needs `catboost` |
| GPT 5-vote majority and vote confidence | `gpt.build_tasks`, `gpt.run_tasks`, `gpt.aggregate` | `model_metrics.csv` (GPT rows; simulated in the demo) |
| Classification metrics (accuracy, balanced accuracy, F1, ROC AUC, confusion counts) | `models.metrics_table` | `model_metrics.csv` |
| Inner-fold confidence cutoffs (target accuracy 0.75) | `gating.select_cutoffs` | `cutoffs.csv` |
| Gates: RF + {GPT, LR, ET} × {agreement, one trusted; agreement only} | `gating.apply_gates` | `gate_summary.csv` |
| Coverage-matched RF / ET comparisons | `gating.matched_coverage` | `matched_coverage.csv` |
| GPT accuracy by vote split | `gating.accuracy_by_vote_split` | `gpt_vote_split.csv` |
| Paired bootstrap of accuracy differences at matched coverage | `bootstrap.paired_accuracy_bootstrap` | `accuracy_bootstrap.csv` |
| Risk–coverage curves (ties enter as whole groups) | `risk_coverage.method_curves`, `curve_points`, `plot_curves` | `risk_coverage_points.csv`, `risk_coverage.png` |
| Shared-range AURC (raw and normalized) | `risk_coverage.shared_range`, `aurc_table` | `aurc.csv` |
| AURC bootstrap (50,000 replicates by default, seed 42, shared multinomial weights) | `risk_coverage.aurc_bootstrap` | `aurc_bootstrap.csv` |
| Two-branch final-vision regression (RF regressor for route 1, median quantile regressor for route 0) | `regression.two_branch` | `regression_audit.csv` |
| Single pooled RF regressor and no-change benchmarks | `regression.pooled_rf` | `regression_metrics.csv` |
| Regression metrics overall, by subgroup and per fold; clipping sensitivity | `regression.metric_tables` | `regression_metrics.csv`, `regression_fold_metrics.csv` |
| Paired bootstrap of MAE differences | `regression.paired_bootstrap` | `regression_bootstrap.csv` |

## Manuscript analyses this package does not reproduce

The package does **not** produce the following outputs or steps of the study. The paths below
name the study's published aggregate files; those files are not part of this repository.
Producing them would need further code, which is out of scope for this release.

**Reporting tables in the study's `results/5_reporting/`** (made by the original `classification_reporting_255.py`):

| Published table | Status in the package |
|---|---|
| `ablation_fixed_operating_points.csv` | Not produced |
| `baseline_characteristics_accepted_vs_deferred.csv` | Not produced |
| `calibrated_baselines_inner_only.csv` | Not produced (inner-only Platt / isotonic calibration is not implemented) |
| `calibrator_parameters_by_fold.csv` | Not produced |
| `confusion_with_deferred_and_acceptance_by_outcome.csv` | Not produced |
| `gate_results_by_outer_fold.csv` | Not produced as a table; per-fold counts could be derived from the gate routes but no function does it |
| `gate_rule_reconstruction_check.csv` | Not produced |
| `overlap_with_coverage_matched_comparators.csv` | Not produced |
| `aurc_bootstrap_uncertainty.csv` | **Produced** in an equivalent form (`aurc_bootstrap.csv`; labels differ, see below) |

**Other published outputs and steps:**

- `results/4_final_vision_regression/non_improved_vs_no_change_patientwise_summary.csv`: not produced.
- `results/summary_report.txt`: not produced.
- `figures/cohort_flow.*` (cohort-flow diagram) and the cohort-building step that made the
  255-patient table from the raw records (`prepare_cohort_255.py`): not included. The package
  starts from an already-built analysis table.
- `figures/risk_coverage_treatment_informed.*` and `figures/risk_coverage_baseline_only.*`: the
  package draws only the combined two-setting figure.
- `results/1_classification/gpt_confusion_*.csv` as separate files: the counts appear only as
  columns of `model_metrics.csv`.
- The GPT-confidence correction step (`correct_gpt_confidence_255.py`) and the verification of
  completed GPT runs (`verify_completed_gpt_and_gate_255.py`): not included. The package computes
  confidence directly with the corrected formula.
- Running the real GPT votes: the package has a client, but no GPT outputs and no cached replies.

## Differences from the original analysis scripts

The original scripts were run once on the restricted records, and the published CSVs come from
them. This package is a rewrite of those scripts, not the scripts themselves. Known differences:

1. **Saved files vs in-memory computation.** The originals wrote and re-read intermediate files
   (cohort table, `outer_folds_255.csv`, per-fold predictions, GPT vote files) and checked them
   against frozen copies. The package recomputes folds and predictions in memory and does not
   read or write those intermediate files.
2. **GPT client.** The originals included resume and retry scripts for long GPT runs
   (`run_gpt_revision_full.py` and its resume variants). The package has one simple client
   (`gpt.submit` + `gpt.collect_votes`) with no resume support. Parsing retries reuse the same
   prompt; the original retry planner refreshed the few-shot examples. Both stop on exhausted
   votes, and transport exceptions in this package are not retried automatically.
3. **GPT reply parser.** The original survives in
   `run_gpt_revision_pilot.py::parse_response`, with its pattern extracted in
   `prepare_gpt_dry_run_255.py` and saved as `parser_regex` in the run manifest. The released
   parser is **not equivalent**. Synthetic comparisons in `tests/test_gpt_examples.py` confirm:

   | Reply format (invented test strings only) | Study parser | Released parser |
   |---|---|---|
   | `label=improved; prob=0.8; reasoning=synthetic` | Accept | Accept |
   | Same fields with case changes, or surrounding prose | Accept | Accept |
   | Missing `reasoning=` field | Reject | Accept |
   | Spaces around `label =` / `prob =` | Reject | Accept |
   | Explicit `+` or `-` sign on the numeric probability | Reject | Accept |
   | Numeric prefix followed by junk or scientific notation | Reject | Accept numeric prefix |
   | Unknown label, absent probability, or wholly nonnumeric probability | Reject | Reject |

   Both perform case-insensitive searches, not full-line validation, ignore the stated
   probability when voting, and do not validate its range. For example, both accept an
   unsigned out-of-range numeric value if the other required syntax is present. The tests
   preserve the study regex as a source-code fixture; they need no study data, live API or
   local study files. This format broadening can change parsing/retry counts and is not a
   claim to reproduce the original run's exact responses.
4. **GPT model name.** The package requests `gpt-4.1-mini`. The study used the snapshot
   `gpt-4.1-mini-2025-04-14`. The alias may point to a different snapshot when called later.
5. **AURC difference labels.** The package labels difference rows
   `normalized AURC difference: A - B`. The originals and the published CSV use
   `normalized AURC difference: A minus B`. The values are computed the same way.
6. **Column names.** The source spreadsheet has an `Age ` column with a trailing space.
   `schema.load_table` strips leading and trailing spaces from every column name, so it is read
   as `Age`.
7. **CatBoost.** As in the originals (`run_comparators_255.py`), CatBoost is fit on outer folds
   only for all 2000 iterations, with `use_best_model=False`, no `eval_set` and no early
   stopping. Neither the originals nor the package reproduces the earlier thesis setup, which
   chose the number of iterations using the test set.
8. **Demo settings.** The demo uses simulated GPT votes, smaller forests (RF 150, ET 100,
   regression 100 trees, against 1200 / 600 / 500 in the study) and 200 bootstrap replicates
   (study: 50,000). The library defaults match the study settings. Only the demo reduces them.

---

## AURC bootstrap CSV: `replicates_with_truncated_shared_range`

This applies to `aurc_bootstrap.csv` from the package and to the published
`results/5_reporting/aurc_bootstrap_uncertainty.csv`. Both compute the column the same way.

- On a **single-method row**, it is the number of bootstrap replicates in which that method's
  risk–coverage curve did not span the whole shared coverage range.
- On a **difference row** (`A - B`, or `A minus B` in the published file), it is
  **the larger of the two method-level counts**, `max(count_A, count_B)`. It is **not** the
  number of replicates in which *either* method was truncated. That number is at least as
  large, and it is not computed.

`replicates_undefined` on a difference row counts replicates in which either method's
normalized AURC is undefined (NaN).

## Data and code availability

The clinical records are restricted (AUBMC) and are not included. This repository is the study's
publicly available analysis code: it contains code, synthetic-data tests and a synthetic demo, and an illustrative workflow banner. There are no patient-level records, study results or figures, trained models, GPT prompts
with patient content, GPT replies, or API keys.

Demo and test outputs are written outside version control (`demo_output/` and `*.csv`/`*.png`
are ignored by `.gitignore`).
