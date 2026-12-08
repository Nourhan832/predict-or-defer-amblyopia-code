"""GPT few-shot classifier: vignettes, prompts, example sampling and vote aggregation.

No prompt built from a real patient is included in this package. The only
example prompt shipped here (``synthetic_prompt``) uses invented profiles.

Calling the OpenAI API is opt-in. ``submit`` refuses to run unless the caller
passes ``allow_network=True`` and the key is supplied through the
``OPENAI_API_KEY`` environment variable. Nothing in the package stores keys,
requests or responses.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

import numpy as np
import pandas as pd

from .schema import (BASELINE_LOGMAR, FINAL_LOGMAR, ID_COLUMN, TREATMENT_FEATURE,
                     synthetic_cohort)

MODEL = "gpt-4.1-mini"
TEMPERATURE = 0.2
TOP_P = 1.0
N_VOTES = 5
MAX_ATTEMPTS = N_VOTES * 3
EXAMPLES_PER_CLASS = 3
SEED = 42
API_URL = "https://api.openai.com/v1/responses"

SYSTEM_PROMPT = """
You are an assistant that predicts whether a child with amblyopia will show
measurable improvement in visual acuity after treatment.

Labels:
- "improved": improvement ≥ 0.15 logMAR
- "no_change": improvement < 0.15 logMAR

Rules:
- Use ONLY the clinical description provided.
- Do NOT invent extra medical details.
- Do NOT assume fixed directional rules (e.g., higher/lower always improves).
- Base reasoning only on the examples and the case.
- Output a short explanation (10–25 words).
- NO references to external guidelines or organizations.

Output format (ONE LINE):
label=<improved/no_change>; prob=<number>; reasoning=<short sentence>
""".strip()

# This parser is more permissive than the surviving study parser: it permits
# spaces around '=', signed numbers and an omitted reasoning field, and stops
# after the numeric prefix. Both use a case-insensitive search, not a full-line
# match. See tests/test_gpt_examples.py and README.md for synthetic format
# comparisons. The stated probability is ignored; only the label is used.
LABEL_RE = re.compile(r"label\s*=\s*(improved|no_change)\s*;\s*prob\s*=\s*[-+]?\d*\.?\d+", re.I)

TARGET_MARKER = "Now classify this patient:"
TREATMENT_SENTENCE = "The child has received patching for about "
FORBIDDEN_IN_PROMPT = (FINAL_LOGMAR, "LogMAR_difference", "LogMAR_improvement",
                       TREATMENT_FEATURE, "Final_LogMAR")


# --------------------------------------------------------------------------- prompts
def vignette(row, setting: str) -> str:
    """Plain-language description of one patient (predictors only, no outcome)."""
    age = int(row["Age"])
    gender = "girl" if int(row["Gender"]) == 0 else "boy"
    refr = []
    if int(row["type_of_ref_hyperopia"]) == 1:
        refr.append("hyperopic")
    if int(row["type_of_ref_myopia"]) == 1:
        refr.append("myopic")
    if not refr:
        refr.append("no major spherical refractive error recorded")
    cause = ("strabismic amblyopia" if int(row["cause_of_amblyopia_Strabismus"]) == 1
             else "non-strabismic amblyopia or other causes")
    text = (f"This is a {age}-year-old {gender} with amblyopia. "
            f"Baseline amblyopic eye visual acuity is {float(row[BASELINE_LOGMAR]):.2f} logMAR. "
            f"The spherical equivalent refraction is {float(row['Amblyopic Eye Se Before']):+.2f} diopters. "
            f"The refractive status is {' and '.join(refr)}. "
            f"The primary cause is {cause}. ")
    if setting == "treatment_informed":
        text += f"{TREATMENT_SENTENCE}{float(row[TREATMENT_FEATURE]):.2f} months."
    else:
        text = text.rstrip()
    return text


def user_prompt(examples: list[tuple[str, str]], target: str) -> str:
    """``examples`` is a list of (label, vignette) pairs; label is improved/no_change."""
    shots = "\n\n".join(f"Example {k}:\nCase: {text}\nOutcome: {label}"
                        for k, (label, text) in enumerate(examples, 1))
    return (f"{shots}\n\n{TARGET_MARKER}\n\nCase: {target}\n\n"
            "Output:\nlabel=<improved/no_change>; prob=<number>; reasoning=<short sentence>")


def check_prompt(prompt: str, setting: str, n_examples: int = 2 * EXAMPLES_PER_CLASS) -> None:
    """Leakage checks applied to every prompt before it is sent."""
    assert prompt.count("Outcome:") == n_examples
    assert "Outcome:" not in prompt.split(TARGET_MARKER, 1)[1], "target outcome leaked"
    for word in FORBIDDEN_IN_PROMPT:
        assert word not in prompt, f"forbidden column name in prompt: {word}"
    if setting == "baseline_only":
        low = prompt.lower()
        assert "patch" not in low and "month" not in low, "treatment information in baseline_only prompt"
    else:
        assert prompt.count(TREATMENT_SENTENCE) == n_examples + 1


# --------------------------------------------------------------------------- sampling
def build_tasks(table: pd.DataFrame, plans: list[dict], setting: str,
                n_votes: int = N_VOTES) -> list[dict]:
    """One task per (plan, held-out patient, vote) with freshly sampled examples.

    For each plan the generator is reset to ``default_rng(42 + outer_fold)``.
    Patients are visited in ``prediction_ids`` order; for every vote, three
    improved and three not-improved examples are drawn without replacement
    from that plan's ``fit_ids`` and then shuffled.
    """
    indexed = table.set_index(ID_COLUMN)
    outer_test = {p["outer_fold"]: set(p["prediction_ids"]) for p in plans if p["kind"] == "outer"}
    tasks = []
    for plan in plans:
        rng = np.random.default_rng(SEED + plan["outer_fold"])
        fit = indexed.loc[plan["fit_ids"]]
        pools = {1: fit.index[fit["y_true"].eq(1)].to_numpy(), 0: fit.index[fit["y_true"].eq(0)].to_numpy()}
        held = set(plan["prediction_ids"])
        for code in plan["prediction_ids"]:
            target = vignette(indexed.loc[code], setting)
            for vote in range(1, n_votes + 1):
                chosen = ([(c, "improved") for c in rng.choice(pools[1], EXAMPLES_PER_CLASS, replace=False)]
                          + [(c, "no_change") for c in rng.choice(pools[0], EXAMPLES_PER_CLASS, replace=False)])
                rng.shuffle(chosen)
                ids = [c for c, _ in chosen]
                assert len(set(ids)) == 2 * EXAMPLES_PER_CLASS
                assert set(ids) <= set(plan["fit_ids"]) and not set(ids) & held
                assert not set(ids) & outer_test[plan["outer_fold"]]
                prompt = user_prompt([(lab, vignette(indexed.loc[c], setting)) for c, lab in chosen], target)
                check_prompt(prompt, setting)
                tasks.append(dict(kind=plan["kind"], outer_fold=plan["outer_fold"],
                                  inner_fold=plan["inner_fold"], **{ID_COLUMN: code}, vote=vote,
                                  example_ids=ids, prompt=prompt))
    return tasks


# --------------------------------------------------------------------------- API
def payload(prompt: str) -> dict:
    return {"model": MODEL, "instructions": SYSTEM_PROMPT, "input": prompt,
            "temperature": TEMPERATURE, "top_p": TOP_P}


def output_text(response: dict) -> str:
    parts = []
    for item in response.get("output", []):
        for content in item.get("content", []) or []:
            if content.get("type") == "output_text":
                parts.append(content.get("text", ""))
    return "".join(parts).strip()


def parse_label(text: str):
    match = LABEL_RE.search((text or "").strip())
    return match.group(1).lower() if match else None


def submit(prompt: str, allow_network: bool = False, timeout: float = 120.0) -> str:
    """Send one prompt to the Responses API and return the reply text.

    Requires ``allow_network=True`` and the ``OPENAI_API_KEY`` environment
    variable. Only use this with data you are authorised to send to OpenAI.
    """
    if not allow_network:
        raise RuntimeError("network access is disabled; pass allow_network=True to call the API")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("set the OPENAI_API_KEY environment variable")
    request = urllib.request.Request(API_URL, data=json.dumps(payload(prompt)).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {key}",
                                              "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return output_text(json.loads(reply.read().decode("utf-8")))


class IncompleteVotesError(RuntimeError):
    """The requested valid-vote count was not reached; no prediction is emitted."""

    def __init__(self, valid_votes: int, required_votes: int, attempts=None):
        self.valid_votes = valid_votes
        self.required_votes = required_votes
        self.attempts = attempts
        detail = f" after {attempts} attempts" if attempts is not None else ""
        super().__init__(f"Incomplete GPT votes: received {valid_votes}/{required_votes} valid votes"
                         f"{detail}; no prediction emitted. Stop and review before retrying.")


def collect_votes(prompts, ask, n_votes: int = N_VOTES, max_attempts: int = MAX_ATTEMPTS) -> list[str]:
    """Ask until ``n_votes`` valid labels are collected or ``max_attempts`` is reached.

    ``prompts`` is a sequence of per-vote prompts; ``ask`` maps a prompt to a
    reply string (``submit`` or a simulator). Invalid replies are retried with
    the same prompt. Raises IncompleteVotesError rather than returning a partial
    vote list when attempts or prompts are exhausted. Exceptions from ``ask``
    propagate without automatic retries (a transport outcome may be uncertain).
    """
    labels, attempts = [], 0
    for prompt in prompts:
        while attempts < max_attempts:
            attempts += 1
            label = parse_label(ask(prompt))
            if label is not None:
                labels.append(label)
                break
        if len(labels) == n_votes or attempts >= max_attempts:
            break
    if len(labels) != n_votes:
        raise IncompleteVotesError(len(labels), n_votes, attempts)
    return labels


def aggregate(labels) -> dict:
    """Prediction from exactly five valid votes, with symmetric integer confidence."""
    n = len(labels)
    if n != N_VOTES:
        raise IncompleteVotesError(n, N_VOTES)
    if any(label not in ("improved", "no_change") for label in labels):
        raise ValueError("votes must be parsed improved/no_change labels")
    improved = sum(lab == "improved" for lab in labels)
    p = (improved + 1) / (n + 2)
    return {"ok": True, "p_improved": p, "yhat": int(p >= 0.5), "n_votes": n,
            "improved_votes": improved, "non_improved_votes": n - improved,
            "conf": (max(improved, n - improved) + 1) / (n + 2)}


def run_tasks(tasks: list[dict], ask, n_votes: int = N_VOTES) -> pd.DataFrame:
    """Emit predictions only after five valid votes for every task.

    A failed task raises immediately; no partial DataFrame is returned and the
    next task is not processed. Errors contain counts, never IDs or prompts.
    """
    if n_votes != N_VOTES:
        raise ValueError("predictions require exactly five valid votes per task")
    frame = pd.DataFrame(tasks)
    keys = ["kind", "outer_fold", "inner_fold", ID_COLUMN]
    rows = []
    for key, group in frame.groupby(keys, sort=False):
        result = aggregate(collect_votes(group.sort_values("vote")["prompt"].tolist(), ask, n_votes))
        rows.append(dict(zip(keys, key), gpt_prob=result["p_improved"], gpt_pred=result["yhat"],
                         gpt_conf=result["conf"], improved_votes=result["improved_votes"],
                         non_improved_votes=result["non_improved_votes"], valid_votes=result["n_votes"]))
    return pd.DataFrame(rows)


def simulated_ask(table: pd.DataFrame, seed: int = 0, noise: float = 0.3):
    """Offline stand-in for the API used by the demo and tests.

    Replies are generated from the invented synthetic cohort's labels with
    random flips. They are not model outputs.
    """
    rng = np.random.default_rng(seed)
    lookup = {vignette(row, s): int(row["y_true"]) for _, row in table.iterrows()
              for s in ("treatment_informed", "baseline_only")}

    def ask(prompt: str) -> str:
        target = prompt.split(f"{TARGET_MARKER}\n\nCase: ", 1)[1].split("\n\nOutput:", 1)[0]
        y = lookup[target] if rng.random() > noise else 1 - lookup[target]
        label = "improved" if y == 1 else "no_change"
        return f"label={label}; prob=0.70; reasoning=simulated reply for the synthetic demo."
    return ask


# --------------------------------------------------------------------------- example
SYNTHETIC_HEADER = "SYNTHETIC EXAMPLE ONLY — all profiles and labels invented, not patient records."
EXAMPLE_SEED = 7
EXAMPLE_COHORT_SIZE = 40


def synthetic_examples(setting: str = "treatment_informed", seed: int = EXAMPLE_SEED):
    """Deterministic few-shot examples and target drawn from ``synthetic_cohort``.

    Returns ``(examples, target)`` where ``examples`` is a shuffled list of
    three improved and three no_change (label, vignette) pairs and ``target``
    is the vignette of a seventh invented profile that is not an example. No
    patient record is read; every profile comes from the synthetic generator.
    """
    cohort = synthetic_cohort(n=EXAMPLE_COHORT_SIZE, seed=seed).set_index(ID_COLUMN)
    rng = np.random.default_rng(seed)
    target_code = rng.choice(cohort.index.to_numpy())
    rest = cohort.drop(index=target_code)
    pools = {1: rest.index[rest["y_true"].eq(1)].to_numpy(), 0: rest.index[rest["y_true"].eq(0)].to_numpy()}
    chosen = ([(c, "improved") for c in rng.choice(pools[1], EXAMPLES_PER_CLASS, replace=False)]
              + [(c, "no_change") for c in rng.choice(pools[0], EXAMPLES_PER_CLASS, replace=False)])
    rng.shuffle(chosen)
    examples = [(label, vignette(cohort.loc[c], setting)) for c, label in chosen]
    return examples, vignette(cohort.loc[target_code], setting)


def synthetic_prompt(setting: str = "treatment_informed", seed: int = EXAMPLE_SEED) -> str:
    """A complete example prompt built only from generated synthetic profiles."""
    examples, target = synthetic_examples(setting, seed)
    prompt = user_prompt(examples, target)
    check_prompt(prompt, setting)
    return prompt
