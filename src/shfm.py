#!/usr/bin/env python3
"""Seattle Heart Failure Model (SHFM) scoring.

Implements the survival model published in:

    Levy WC, Mozaffarian D, Linker DT, et al.
    "The Seattle Heart Failure Model: Prediction of Survival in Heart Failure."
    Circulation. 2006;113(11):1424-1433. doi:10.1161/CIRCULATIONAHA.105.584102

The SHFM score is a linear predictor from a multivariate Cox model:

    score = (age/10)*ln(1.09) + male*ln(1.089) + NYHA*ln(1.60)
          + (100/LVEF)*ln(1.03) + ischemic*ln(1.354) + (SBP/10)*ln(0.877)
          + diuretic_dose_mg_per_kg*ln(1.178)
          + allopurinol*ln(1.571) + statin*ln(0.63) + ACEi*ln(0.77)
          + beta_blocker*ln(0.66) + ARB*ln(0.85) + K_sparing*ln(0.74)
          + ICD*ln(0.73) + BiV_ICD*ln(0.79) + BiV_pacer*ln(1.0)
          + (138 - Na)*ln(1.05) + (100/cholesterol)*ln(2.206)
          + hemoglobin_term + (lymphocytes/5)*ln(0.897)
          + uric_acid*ln(1.064)

    hemoglobin_term = (16 - Hgb)*ln(1.124)  if Hgb < 16 g/dL
                    = (Hgb - 16)*ln(1.336)  if Hgb >= 16 g/dL

    diuretic_dose = (furosemide + 2*torsemide + 26.7*bumetanide
                     + 40*metolazone + 3.2*hydrochlorothiazide) / weight_kg
                    (daily doses in mg, weight in kg)

Predicted survival uses the baseline hazard lambda = 0.0405 / year:

    S(t) = exp(-lambda * t * exp(score))

Input-value clamps used by the published calculator:
    systolic BP capped at 160 mmHg, sodium capped at 138 mmol/L,
    lymphocytes capped at 47 %, uric acid floored at 3.4 mg/dL.

Missing data policy
-------------------
Every patient is scored, but every value that had to be assumed is reported:
  * binary fields (medications, devices, ischemic etiology) missing
    -> assumed 0 ("not present / not taking")
  * continuous fields missing
    -> imputed with the cohort median of that column when >= 5 patients
       have a value, otherwise with a documented population default
  * a per-patient `missing_fields` column and a cohort-level summary
    are always produced; `--strict` refuses to score incomplete rows.
"""

import argparse
import math
import sys

import pandas as pd

LAMBDA = 0.0405  # baseline yearly hazard (Levy 2006, PRAISE-1 derivation)

LN = math.log

# Population defaults used only when a continuous value is missing and the
# cohort itself is too small/empty to provide a median. Values reflect a
# typical systolic-heart-failure population (SHFM derivation cohort).
POPULATION_DEFAULTS = {
    "age_years": 65.0,
    "nyha_class": 3.0,
    "lvef_percent": 25.0,
    "systolic_bp_mmhg": 110.0,
    "sodium_mmol_l": 138.0,
    "cholesterol_mg_dl": 180.0,
    "hemoglobin_g_dl": 13.0,
    "lymphocytes_percent": 24.0,
    "uric_acid_mg_dl": 7.0,
    "weight_kg": 80.0,
}

CONTINUOUS_FIELDS = list(POPULATION_DEFAULTS)

BINARY_FIELDS = [
    "sex_male",
    "ischemic_etiology",
    "med_acei",
    "med_arb",
    "med_beta_blocker",
    "med_statin",
    "med_allopurinol",
    "med_k_sparing_diuretic",
    "dev_icd",
    "dev_biv_pacemaker",
    "dev_biv_icd",
]

DIURETIC_FIELDS = [
    "furosemide_mg_per_day",
    "torsemide_mg_per_day",
    "bumetanide_mg_per_day",
    "metolazone_mg_per_day",
    "hctz_mg_per_day",
]

ALL_MODEL_FIELDS = CONTINUOUS_FIELDS + BINARY_FIELDS + DIURETIC_FIELDS

FIELD_DESCRIPTIONS = {
    "age_years": "Age in years",
    "sex_male": "Sex (1 = male, 0 = female; also accepts M/F, male/female)",
    "nyha_class": "NYHA functional class (1-4)",
    "lvef_percent": "Left-ventricular ejection fraction (%)",
    "ischemic_etiology": "Ischemic cause of heart failure (1 = yes, 0 = no)",
    "systolic_bp_mmhg": "Systolic blood pressure (mmHg)",
    "sodium_mmol_l": "Serum sodium (mmol/L)",
    "cholesterol_mg_dl": "Total cholesterol (mg/dL)",
    "hemoglobin_g_dl": "Hemoglobin (g/dL)",
    "lymphocytes_percent": "Lymphocytes (% of white cells)",
    "uric_acid_mg_dl": "Uric acid (mg/dL)",
    "weight_kg": "Body weight (kg)",
    "furosemide_mg_per_day": "Furosemide total daily dose (mg)",
    "torsemide_mg_per_day": "Torsemide total daily dose (mg)",
    "bumetanide_mg_per_day": "Bumetanide total daily dose (mg)",
    "metolazone_mg_per_day": "Metolazone total daily dose (mg)",
    "hctz_mg_per_day": "Hydrochlorothiazide total daily dose (mg)",
    "med_acei": "On ACE inhibitor (1/0)",
    "med_arb": "On angiotensin receptor blocker (1/0)",
    "med_beta_blocker": "On beta-blocker (1/0)",
    "med_statin": "On statin (1/0)",
    "med_allopurinol": "On allopurinol (1/0)",
    "med_k_sparing_diuretic": "On potassium-sparing diuretic (1/0)",
    "dev_icd": "Has implantable cardioverter-defibrillator (1/0)",
    "dev_biv_pacemaker": "Has biventricular pacemaker / CRT-P (1/0)",
    "dev_biv_icd": "Has biventricular ICD / CRT-D (1/0)",
}

OUTCOME_FIELDS = {
    "followup_days": "Days from baseline to death or last follow-up "
                     "(only needed for the `evaluate` step)",
    "died": "1 = died at `followup_days`, 0 = alive at last follow-up "
            "(only needed for the `evaluate` step)",
}

# Plausibility windows used by `validate` to catch unit mix-ups. Values
# outside these are only warned about, never rejected.
PLAUSIBLE_RANGES = {
    "age_years": (18, 110),
    "nyha_class": (1, 4),
    "lvef_percent": (5, 80),
    "systolic_bp_mmhg": (60, 250),
    "sodium_mmol_l": (110, 160),
    "cholesterol_mg_dl": (50, 500),
    "hemoglobin_g_dl": (4, 20),
    "lymphocytes_percent": (1, 60),
    "uric_acid_mg_dl": (1, 20),
    "weight_kg": (30, 250),
    "furosemide_mg_per_day": (0, 1000),
    "torsemide_mg_per_day": (0, 400),
    "bumetanide_mg_per_day": (0, 20),
    "metolazone_mg_per_day": (0, 40),
    "hctz_mg_per_day": (0, 200),
}

TRUE_STRINGS = {"1", "1.0", "y", "yes", "true", "t", "m", "male"}
FALSE_STRINGS = {"0", "0.0", "n", "no", "false", "f", "female"}


def parse_binary(value):
    """Return 0.0/1.0 or None when missing/unparseable."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = str(value).strip().lower()
    if s in TRUE_STRINGS:
        return 1.0
    if s in FALSE_STRINGS:
        return 0.0
    return None


def parse_number(value):
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(v):
        return None
    return v


def shfm_score(p):
    """Compute the SHFM linear predictor from a dict of complete inputs."""
    sbp = min(p["systolic_bp_mmhg"], 160.0)
    sodium = min(p["sodium_mmol_l"], 138.0)
    lymph = min(p["lymphocytes_percent"], 47.0)
    uric = max(p["uric_acid_mg_dl"], 3.4)
    lvef = max(p["lvef_percent"], 1.0)
    chol = max(p["cholesterol_mg_dl"], 1.0)
    hgb = p["hemoglobin_g_dl"]

    diuretic_daily_mg = (
        p["furosemide_mg_per_day"]
        + 2.0 * p["torsemide_mg_per_day"]
        + 26.7 * p["bumetanide_mg_per_day"]
        + 40.0 * p["metolazone_mg_per_day"]
        + 3.2 * p["hctz_mg_per_day"]
    )
    diuretic_dose = diuretic_daily_mg / max(p["weight_kg"], 1.0)

    if hgb < 16.0:
        hgb_term = (16.0 - hgb) * LN(1.124)
    else:
        hgb_term = (hgb - 16.0) * LN(1.336)

    score = (
        (p["age_years"] / 10.0) * LN(1.09)
        + p["sex_male"] * LN(1.089)
        + p["nyha_class"] * LN(1.60)
        + (100.0 / lvef) * LN(1.03)
        + p["ischemic_etiology"] * LN(1.354)
        + (sbp / 10.0) * LN(0.877)
        + diuretic_dose * LN(1.178)
        + p["med_allopurinol"] * LN(1.571)
        + p["med_statin"] * LN(0.63)
        + p["med_acei"] * LN(0.77)
        + p["med_beta_blocker"] * LN(0.66)
        + p["med_arb"] * LN(0.85)
        + p["med_k_sparing_diuretic"] * LN(0.74)
        + p["dev_icd"] * LN(0.73)
        + p["dev_biv_icd"] * LN(0.79)
        + p["dev_biv_pacemaker"] * LN(1.0)
        + max(138.0 - sodium, 0.0) * LN(1.05)
        + (100.0 / chol) * LN(2.206)
        + hgb_term
        + (lymph / 5.0) * LN(0.897)
        + uric * LN(1.064)
    )
    return score


def survival(score, years):
    return math.exp(-LAMBDA * years * math.exp(score))


def mean_life_expectancy(score):
    """Mean survival time in years under S(t) = exp(-lambda*t*exp(score))."""
    return 1.0 / (LAMBDA * math.exp(score))


def score_dataframe(df, strict=False, report=sys.stderr):
    """Score every row of `df`; returns (results_df, missing_summary_df)."""
    n = len(df)

    # Cohort medians for imputing continuous fields.
    medians = {}
    for col in CONTINUOUS_FIELDS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(vals) >= 5:
                medians[col] = float(vals.median())

    absent_columns = [c for c in ALL_MODEL_FIELDS if c not in df.columns]

    rows = []
    missing_counts = {c: 0 for c in ALL_MODEL_FIELDS}
    for _, raw in df.iterrows():
        p = {}
        missing = []
        for col in CONTINUOUS_FIELDS:
            v = parse_number(raw.get(col))
            if v is None:
                missing.append(col)
                missing_counts[col] += 1
                v = medians.get(col, POPULATION_DEFAULTS[col])
            p[col] = v
        for col in BINARY_FIELDS:
            v = parse_binary(raw.get(col))
            if v is None:
                missing.append(col)
                missing_counts[col] += 1
                v = 0.0
            p[col] = v
        for col in DIURETIC_FIELDS:
            v = parse_number(raw.get(col))
            if v is None:
                missing.append(col)
                missing_counts[col] += 1
                v = 0.0
            p[col] = v

        out = dict(raw)
        if strict and missing:
            out.update(
                shfm_score=None, survival_1yr=None, survival_2yr=None,
                survival_5yr=None, mean_life_expectancy_years=None,
            )
        else:
            s = shfm_score(p)
            out.update(
                shfm_score=round(s, 4),
                survival_1yr=round(survival(s, 1.0), 4),
                survival_2yr=round(survival(s, 2.0), 4),
                survival_5yr=round(survival(s, 5.0), 4),
                mean_life_expectancy_years=round(mean_life_expectancy(s), 2),
            )
        out["n_missing"] = len(missing)
        out["missing_fields"] = ";".join(missing)
        rows.append(out)

    results = pd.DataFrame(rows)

    # ---- human-readable missing-data report -------------------------------
    print("=" * 72, file=report)
    print("SHFM missing-data report", file=report)
    print("=" * 72, file=report)
    if absent_columns:
        print(
            f"\n{len(absent_columns)} input column(s) the model needs are "
            "entirely absent from your file:",
            file=report,
        )
        for c in absent_columns:
            print(f"  - {c:<26s} {FIELD_DESCRIPTIONS[c]}", file=report)
    partially = [
        (c, k) for c, k in missing_counts.items()
        if 0 < k and c not in absent_columns
    ]
    if partially:
        print("\nColumns present but missing values for some patients:", file=report)
        for c, k in sorted(partially, key=lambda x: -x[1]):
            print(f"  - {c:<26s} missing for {k}/{n} patients", file=report)
    if not absent_columns and not partially:
        print("\nNo missing data - all model inputs were provided.", file=report)
    else:
        if strict:
            n_skipped = int((results["n_missing"] > 0).sum())
            print(
                f"\n--strict: {n_skipped}/{n} incomplete patients were NOT "
                "scored (blank predictions).",
                file=report,
            )
        else:
            print(
                "\nHow the gaps were filled (each affected patient is flagged "
                "in the `missing_fields` output column):",
                file=report,
            )
            print(
                "  * missing medications / devices / etiology -> assumed "
                "absent (0)",
                file=report,
            )
            print(
                "  * missing diuretic doses -> assumed 0 mg/day",
                file=report,
            )
            for c in CONTINUOUS_FIELDS:
                if missing_counts[c] > 0:
                    if c in medians:
                        print(
                            f"  * {c} -> cohort median {medians[c]:.1f}",
                            file=report,
                        )
                    else:
                        print(
                            f"  * {c} -> population default "
                            f"{POPULATION_DEFAULTS[c]:.1f}",
                            file=report,
                        )
            print(
                "\nPredictions for flagged patients are approximations; "
                "collect the listed variables for a reliable estimate.",
                file=report,
            )
    print("=" * 72, file=report)

    summary = pd.DataFrame(
        {
            "field": list(missing_counts),
            "n_missing": [missing_counts[c] for c in missing_counts],
            "n_patients": n,
            "column_absent": [c in absent_columns for c in missing_counts],
        }
    )
    return results, summary


def load_mapping(path):
    """Read a column-mapping CSV: header `model_column,your_column`.

    Returns {your_column: model_column} for pandas .rename(). Exits with a
    clear message on malformed files or unknown model columns.
    """
    try:
        m = pd.read_csv(path, dtype=str)
    except Exception as exc:
        sys.exit(f"Could not read mapping file '{path}': {exc}")
    m.columns = [c.strip().lower() for c in m.columns]
    if not {"model_column", "your_column"}.issubset(m.columns):
        sys.exit(
            f"Mapping file '{path}' must have two columns with the header "
            "line: model_column,your_column"
        )
    known = set(ALL_MODEL_FIELDS) | set(OUTCOME_FIELDS) | {"patient_id"}
    rename = {}
    for _, row in m.iterrows():
        model_col = str(row["model_column"]).strip()
        your_col = str(row["your_column"]).strip()
        if not model_col or not your_col or model_col.lower() == "nan":
            continue
        if model_col not in known:
            sys.exit(
                f"Mapping file: '{model_col}' is not a model column. "
                f"Valid names: {', '.join(sorted(known))}"
            )
        if model_col in rename.values():
            sys.exit(
                f"Mapping file: model column '{model_col}' is mapped twice."
            )
        rename[your_col] = model_col
    if not rename:
        sys.exit(f"Mapping file '{path}' contains no usable rows.")
    return rename


def apply_mapping(df, rename, report=sys.stderr):
    """Rename the user's columns to model names; warn about unmatched ones."""
    absent = [src for src in rename if src not in df.columns]
    if absent:
        print(
            "Warning: the mapping file mentions column(s) not present in "
            "your data file: " + ", ".join(absent),
            file=report,
        )
    return df.rename(
        columns={src: dst for src, dst in rename.items() if src in df.columns}
    )


def validate_data(df, report=sys.stdout):
    """Check a (already mapped) input table; return a shell exit code.

    0 = every model input present and clean, 1 = usable but with gaps or
    warnings, 2 = not usable.
    """
    n = len(df)
    print("=" * 72, file=report)
    print("SHFM input check", file=report)
    print("=" * 72, file=report)
    if n == 0:
        print("The file contains no patient rows - nothing to score.",
              file=report)
        return 2

    present = [c for c in ALL_MODEL_FIELDS if c in df.columns]
    absent = [c for c in ALL_MODEL_FIELDS if c not in df.columns]
    extra = [
        c for c in df.columns
        if c not in ALL_MODEL_FIELDS and c not in OUTCOME_FIELDS
        and c != "patient_id"
    ]

    print(f"\nPatients (rows)          : {n}", file=report)
    print(f"Model inputs found       : {len(present)}/{len(ALL_MODEL_FIELDS)} "
          "columns", file=report)
    if "patient_id" not in df.columns:
        print("No `patient_id` column - rows will only be identifiable by "
              "their position.", file=report)

    if absent:
        print(
            f"\nMISSING columns - the model needs these {len(absent)} "
            "inputs but your file has no column for them:",
            file=report,
        )
        for c in absent:
            print(f"  - {c:<26s} {FIELD_DESCRIPTIONS[c]}", file=report)
        print(
            "\n  If a column exists under a different name, add it to your "
            "mapping file\n  (see examples/dummy_mapping.csv). If the data "
            "was never collected, you can\n  still score: the gap will be "
            "imputed and clearly flagged.",
            file=report,
        )

    problems = False
    gap_lines, parse_lines, range_lines = [], [], []
    for c in present:
        col = df[c]
        blank = col.isna() | (col.astype(str).str.strip() == "")
        if c in BINARY_FIELDS:
            bad = ~blank & col.map(parse_binary).isna()
        else:
            bad = ~blank & pd.to_numeric(col, errors="coerce").isna()
        if blank.any():
            gap_lines.append(f"  - {c:<26s} {int(blank.sum())}/{n} empty")
        if bad.any():
            example = col[bad].iloc[0]
            parse_lines.append(
                f"  - {c:<26s} {int(bad.sum())}/{n} not understood "
                f"(e.g. '{example}')"
            )
        if c in PLAUSIBLE_RANGES:
            lo, hi = PLAUSIBLE_RANGES[c]
            vals = pd.to_numeric(col, errors="coerce")
            out = vals.notna() & ((vals < lo) | (vals > hi))
            if out.any():
                example = vals[out].iloc[0]
                range_lines.append(
                    f"  - {c:<26s} {int(out.sum())}/{n} outside {lo}-{hi} "
                    f"(e.g. {example:g}) - check the units!"
                )
    if gap_lines:
        print("\nEmpty cells (will be imputed and flagged when scoring):",
              file=report)
        print("\n".join(gap_lines), file=report)
    if parse_lines:
        problems = True
        print("\nValues that could not be understood (treated as missing):",
              file=report)
        print("\n".join(parse_lines), file=report)
    if range_lines:
        problems = True
        print("\nValues outside the plausible range (still used as-is - "
              "please double-check):", file=report)
        print("\n".join(range_lines), file=report)

    if extra:
        print(
            f"\nIgnored columns (carried through to the output unchanged): "
            + ", ".join(str(c) for c in extra),
            file=report,
        )

    have_outcome = all(c in df.columns for c in OUTCOME_FIELDS)
    print(
        "\nOutcome columns for `evaluate` (followup_days, died): "
        + ("found" if have_outcome else "not found - scoring works, but "
           "`evaluate` will not"),
        file=report,
    )

    print("", file=report)
    if not present:
        print("VERDICT: no model input columns were recognised - this file "
              "cannot be scored.\nUse a mapping file to declare your column "
              "names (see the README).", file=report)
        code = 2
    elif absent or gap_lines or problems:
        print("VERDICT: this file CAN be scored. Missing or problem values "
              "will be imputed\nand every affected patient will be flagged "
              "in the output.", file=report)
        code = 1
    else:
        print("VERDICT: this file is complete - every model input is "
              "present and clean.", file=report)
        code = 0
    print("=" * 72, file=report)
    return code


def read_input(input_csv, mapping_path):
    df = pd.read_csv(input_csv)
    if mapping_path:
        df = apply_mapping(df, load_mapping(mapping_path))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Seattle Heart Failure Model: check and score patient CSVs."
    )
    sub = ap.add_subparsers(dest="command", required=True)

    sc = sub.add_parser("score", help="score patients")
    sc.add_argument("input_csv", help="CSV with one row per patient")
    sc.add_argument("output_csv", help="where to write the scored CSV")
    sc.add_argument(
        "--mapping", default=None, metavar="MAP_CSV",
        help="CSV declaring your column names (model_column,your_column)",
    )
    sc.add_argument(
        "--strict", action="store_true",
        help="do not impute: leave predictions blank for incomplete patients",
    )
    sc.add_argument(
        "--missing-report-csv", default=None,
        help="also write the per-field missing-data summary to this CSV",
    )

    va = sub.add_parser(
        "validate", help="check an input file without scoring it"
    )
    va.add_argument("input_csv", help="CSV with one row per patient")
    va.add_argument(
        "--mapping", default=None, metavar="MAP_CSV",
        help="CSV declaring your column names (model_column,your_column)",
    )

    args = ap.parse_args(argv)
    df = read_input(args.input_csv, args.mapping)

    if args.command == "validate":
        sys.exit(validate_data(df))

    if df.empty:
        sys.exit("Input file contains no patient rows.")
    results, summary = score_dataframe(df, strict=args.strict)
    results.to_csv(args.output_csv, index=False)
    if args.missing_report_csv:
        summary.to_csv(args.missing_report_csv, index=False)

    scored = results["shfm_score"].notna().sum()
    print(f"\nScored {scored}/{len(results)} patients -> {args.output_csv}")
    if scored:
        s1 = results["survival_1yr"].dropna()
        print(
            f"Predicted 1-year survival: mean {s1.mean():.1%} "
            f"(range {s1.min():.1%} - {s1.max():.1%})"
        )


if __name__ == "__main__":
    main()
