"""Input schema, outcome label and a synthetic-data generator.

The restricted study table is not distributed. Code that needs patient-level
input expects a table with the columns below. Everything in this module that
produces rows (``synthetic_cohort``) generates invented values only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ID_COLUMN = "Code"
BASELINE_LOGMAR = "Amblyopic Eye logMAR Before"
FINAL_LOGMAR = "Amblyopic LogMAR latest"
IMPROVEMENT_THRESHOLD = 0.15

# Predictor order used for every model. In the original spreadsheet the age
# column header carried a trailing space ("Age "); ``load_table`` strips
# whitespace from all headers, so the package uses "Age".
FEATURES = [
    "Amblyopic Eye logMAR Before",
    "type_of_ref_hyperopia",
    "cause_of_amblyopia_Strabismus",
    "Age",
    "Amblyopic Eye Se Before",
    "PatchingDurationCont",
    "type_of_ref_myopia",
    "Gender",
]
TREATMENT_FEATURE = "PatchingDurationCont"
BINARY_FEATURES = [
    "type_of_ref_hyperopia",
    "cause_of_amblyopia_Strabismus",
    "type_of_ref_myopia",
    "Gender",
]
SETTINGS = {
    "treatment_informed": list(FEATURES),
    "baseline_only": [c for c in FEATURES if c != TREATMENT_FEATURE],
}
REQUIRED_COLUMNS = [ID_COLUMN, *FEATURES, FINAL_LOGMAR]


def outcome_label(table: pd.DataFrame) -> pd.Series:
    """1 = improved (baseline minus final logMAR >= 0.15), 0 = not improved."""
    gain = table[BASELINE_LOGMAR] - table[FINAL_LOGMAR]
    return gain.ge(IMPROVEMENT_THRESHOLD).astype(int)


def load_table(path) -> pd.DataFrame:
    """Read a CSV or Excel input, normalise headers and validate it."""
    path = str(path)
    if path.lower().endswith((".xlsx", ".xls")):
        table = pd.read_excel(path, dtype={ID_COLUMN: str})
    else:
        table = pd.read_csv(path, dtype={ID_COLUMN: str})
    table.columns = [str(c).strip() for c in table.columns]
    return validate(table)


def validate(table: pd.DataFrame) -> pd.DataFrame:
    """Check required columns, uniqueness, completeness and binary codes.

    Returns a copy with an added ``y_true`` column. Row order is kept, because
    the stratified fold assignment depends on it.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    table = table.reset_index(drop=True).copy()
    table[ID_COLUMN] = table[ID_COLUMN].astype(str)
    if not table[ID_COLUMN].is_unique:
        raise ValueError("identifier column must be unique")
    if table[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("required columns must not contain missing values")
    for column in BINARY_FEATURES:
        if not set(pd.unique(table[column])) <= {0, 1}:
            raise ValueError(f"{column} must be coded 0/1")
    table["y_true"] = outcome_label(table)
    if table["y_true"].nunique() != 2:
        raise ValueError("both outcome classes must be present")
    return table


def synthetic_cohort(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Generate an invented cohort with the study schema.

    Values are drawn from simple made-up distributions. They do not describe,
    resemble or derive from any real patient or from the study data.
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(3, 12, n)
    gender = rng.integers(0, 2, n)
    hyperopia = rng.binomial(1, 0.6, n)
    myopia = np.where(hyperopia == 1, 0, rng.binomial(1, 0.4, n))
    strabismus = rng.binomial(1, 0.4, n)
    se = np.where(hyperopia == 1, rng.uniform(0.5, 6.0, n),
                  np.where(myopia == 1, rng.uniform(-6.0, -0.5, n), rng.uniform(-0.5, 0.5, n)))
    baseline = np.round(rng.uniform(0.2, 1.2, n), 2)
    duration = np.round(rng.uniform(1.0, 12.0, n) * 4) / 4
    signal = 1.8 * (baseline - 0.6) - 0.15 * (age - 7) + 0.08 * (duration - 6) - 0.3 * strabismus
    p_improve = 1 / (1 + np.exp(-signal))
    improved = rng.random(n) < p_improve
    gain = np.where(improved, rng.uniform(0.15, 0.6, n), rng.uniform(-0.05, 0.14, n))
    final = np.round(np.maximum(baseline - gain, -0.1), 3)
    # keep the label consistent after rounding
    final = np.where(improved & (baseline - final < IMPROVEMENT_THRESHOLD), baseline - IMPROVEMENT_THRESHOLD - 0.01, final)
    final = np.where(~improved & (baseline - final >= IMPROVEMENT_THRESHOLD), baseline - 0.10, final)
    table = pd.DataFrame({
        ID_COLUMN: [f"SYN-{i:03d}" for i in range(1, n + 1)],
        "Amblyopic Eye logMAR Before": baseline,
        "type_of_ref_hyperopia": hyperopia,
        "cause_of_amblyopia_Strabismus": strabismus,
        "Age": age,
        "Amblyopic Eye Se Before": np.round(se, 2),
        "PatchingDurationCont": duration,
        "type_of_ref_myopia": myopia,
        "Gender": gender,
        FINAL_LOGMAR: np.round(final, 3),
    })
    return validate(table)
