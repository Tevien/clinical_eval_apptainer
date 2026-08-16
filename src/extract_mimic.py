#!/usr/bin/env python3
"""Build a Seattle Heart Failure Model input CSV from a MIMIC-IV directory.

Works with both the open MIMIC-IV demo and the full credentialed MIMIC-IV
(any directory that contains `hosp/` and optionally `icu/` subfolders with
the standard .csv.gz tables).

Cohort: every patient with a heart-failure diagnosis code
(ICD-9 428.x or ICD-10 I50.x). The index admission is the first admission
carrying such a code; all model inputs are taken from that admission
(closest lab value to admission, median systolic BP, medications
prescribed during the admission).

Variables that structured MIMIC-IV data cannot provide - NYHA class,
LVEF, and device status (these live in clinical notes / echo reports) -
are left empty on purpose: the scoring step will detect and report them.

Outcome columns for evaluation: `followup_days` and `died` are derived
from the social-security/state death date (patients.dod), censored at
365 days after the index admission.
"""

import argparse
import os
import re
import sys

import pandas as pd

CENSOR_DAYS = 365

MED_PATTERNS = {
    "med_acei": r"lisinopril|enalapril|captopril|ramipril|quinapril|benazepril|fosinopril|trandolapril|perindopril|moexipril",
    "med_arb": r"losartan|valsartan|candesartan|irbesartan|olmesartan|telmisartan|azilsartan|eprosartan",
    "med_beta_blocker": r"metoprolol|carvedilol|bisoprolol|atenolol|propranolol|labetalol|nebivolol|nadolol",
    "med_statin": r"atorvastatin|simvastatin|rosuvastatin|pravastatin|lovastatin|fluvastatin|pitavastatin",
    "med_allopurinol": r"allopurinol",
    "med_k_sparing_diuretic": r"spironolactone|eplerenone|amiloride|triamterene",
}

DIURETIC_PATTERNS = {
    "furosemide_mg_per_day": r"furosemide|lasix",
    "torsemide_mg_per_day": r"torsemide",
    "bumetanide_mg_per_day": r"bumetanide",
    "metolazone_mg_per_day": r"metolazone",
    "hctz_mg_per_day": r"hydrochlorothiazide",
}

# (label, fluid, category) in d_labitems -> model column
LAB_SPECS = {
    "sodium_mmol_l": ("Sodium", "Blood", "Chemistry"),
    "cholesterol_mg_dl": ("Cholesterol, Total", "Blood", "Chemistry"),
    "uric_acid_mg_dl": ("Uric Acid", "Blood", "Chemistry"),
    "hemoglobin_g_dl": ("Hemoglobin", "Blood", "Hematology"),
    "lymphocytes_percent": ("Lymphocytes", "Blood", "Hematology"),
}

SBP_ITEM_LABELS = [
    "Non Invasive Blood Pressure systolic",
    "Arterial Blood Pressure systolic",
    "Manual Blood Pressure Systolic Left",
    "Manual Blood Pressure Systolic Right",
]
WEIGHT_KG_LABELS = ["Admission Weight (Kg)", "Daily Weight"]
WEIGHT_LB_LABELS = ["Admission Weight (lbs.)"]


def read_table(root, relpath, **kwargs):
    path = os.path.join(root, relpath)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, low_memory=False, **kwargs)


def first_dose_number(text):
    """'20-40' -> 20.0 ; '12.5' -> 12.5 ; junk -> None."""
    m = re.search(r"\d+(\.\d+)?", str(text))
    return float(m.group(0)) if m else None


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Extract SHFM inputs from a MIMIC-IV directory."
    )
    ap.add_argument("mimic_dir", help="folder containing hosp/ (and icu/)")
    ap.add_argument("output_csv", help="where to write the SHFM input CSV")
    args = ap.parse_args(argv)

    root = args.mimic_dir
    if not os.path.isdir(os.path.join(root, "hosp")):
        sys.exit(
            f"'{root}' does not look like a MIMIC-IV directory "
            "(no hosp/ subfolder found)."
        )

    print("Loading hospital tables ...")
    patients = read_table(root, "hosp/patients.csv.gz")
    admissions = read_table(
        root, "hosp/admissions.csv.gz",
        parse_dates=["admittime", "dischtime"],
    )
    diagnoses = read_table(root, "hosp/diagnoses_icd.csv.gz")

    hf = diagnoses[
        diagnoses.icd_code.astype(str).str.startswith(("I50", "428"))
    ]
    hf_hadms = admissions[admissions.hadm_id.isin(hf.hadm_id)]
    index_adm = (
        hf_hadms.sort_values("admittime")
        .groupby("subject_id", as_index=False)
        .first()[["subject_id", "hadm_id", "admittime", "dischtime"]]
    )
    print(
        f"Heart-failure cohort: {len(index_adm)} patients "
        f"({len(hf)} HF diagnosis rows)."
    )
    cohort = index_adm.merge(
        patients[["subject_id", "gender", "anchor_age", "anchor_year", "dod"]],
        on="subject_id",
    )
    cohort["age_years"] = (
        cohort.anchor_age
        + (cohort.admittime.dt.year - cohort.anchor_year)
    ).clip(upper=91)  # ages >89 are shifted in MIMIC
    cohort["sex_male"] = (cohort.gender == "M").astype(int)

    # ---- labs: value closest to admission within the index stay ----------
    print("Extracting laboratory values ...")
    d_labitems = read_table(root, "hosp/d_labitems.csv.gz")
    wanted_ids = {}
    for col, (label, fluid, cat) in LAB_SPECS.items():
        ids = d_labitems[
            (d_labitems.label == label)
            & (d_labitems.fluid == fluid)
            & (d_labitems.category == cat)
        ].itemid.tolist()
        wanted_ids[col] = set(ids)
    all_ids = set().union(*wanted_ids.values())

    labs = read_table(
        root, "hosp/labevents.csv.gz",
        usecols=["hadm_id", "itemid", "charttime", "valuenum"],
        parse_dates=["charttime"],
    )
    labs = labs[
        labs.itemid.isin(all_ids)
        & labs.hadm_id.isin(cohort.hadm_id)
        & labs.valuenum.notna()
    ].merge(cohort[["hadm_id", "admittime"]], on="hadm_id")

    for col, ids in wanted_ids.items():
        sub = labs[labs.itemid.isin(ids)].copy()
        if sub.empty:
            cohort[col] = float("nan")
            continue
        sub["dist"] = (sub.charttime - sub.admittime).abs()
        best = (
            sub.sort_values("dist")
            .groupby("hadm_id", as_index=False)
            .first()[["hadm_id", "valuenum"]]
            .rename(columns={"valuenum": col})
        )
        cohort = cohort.merge(best, on="hadm_id", how="left")

    # ---- vitals & weight from the ICU chart (if the patient went to ICU) -
    print("Extracting vital signs and weight ...")
    d_items = read_table(root, "icu/d_items.csv.gz")
    chart = read_table(
        root, "icu/chartevents.csv.gz",
        usecols=["hadm_id", "itemid", "valuenum"],
    )
    if d_items is not None and chart is not None:
        def ids_for(labels):
            return set(d_items[d_items.label.isin(labels)].itemid)

        chart = chart[chart.hadm_id.isin(cohort.hadm_id) & chart.valuenum.notna()]

        sbp = chart[chart.itemid.isin(ids_for(SBP_ITEM_LABELS))]
        sbp = (
            sbp[(sbp.valuenum > 30) & (sbp.valuenum < 300)]
            .groupby("hadm_id").valuenum.median()
            .rename("systolic_bp_mmhg").reset_index()
        )
        cohort = cohort.merge(sbp, on="hadm_id", how="left")

        wkg = chart[chart.itemid.isin(ids_for(WEIGHT_KG_LABELS))]
        wkg = (
            wkg[(wkg.valuenum > 20) & (wkg.valuenum < 400)]
            .groupby("hadm_id").valuenum.median()
            .rename("weight_kg").reset_index()
        )
        cohort = cohort.merge(wkg, on="hadm_id", how="left")

        wlb = chart[chart.itemid.isin(ids_for(WEIGHT_LB_LABELS))]
        if not wlb.empty:
            wlb = (
                (wlb.groupby("hadm_id").valuenum.median() * 0.45359)
                .rename("weight_kg_lb").reset_index()
            )
            cohort = cohort.merge(wlb, on="hadm_id", how="left")
            cohort["weight_kg"] = cohort.weight_kg.fillna(
                cohort.pop("weight_kg_lb")
            )
    else:
        cohort["systolic_bp_mmhg"] = float("nan")
        cohort["weight_kg"] = float("nan")

    # fallback: outpatient measurements (omr) for non-ICU patients
    omr = read_table(root, "hosp/omr.csv.gz")
    if omr is not None:
        bp = omr[omr.result_name.str.contains("Blood Pressure", na=False)].copy()
        bp["sbp"] = pd.to_numeric(
            bp.result_value.astype(str).str.split("/").str[0], errors="coerce"
        )
        bp = bp.groupby("subject_id").sbp.median().rename("sbp_omr").reset_index()
        cohort = cohort.merge(bp, on="subject_id", how="left")
        cohort["systolic_bp_mmhg"] = cohort.systolic_bp_mmhg.fillna(
            cohort.pop("sbp_omr")
        )

        wt = omr[omr.result_name.str.startswith("Weight", na=False)].copy()
        wt["wkg"] = pd.to_numeric(wt.result_value, errors="coerce") * 0.45359
        wt = wt.groupby("subject_id").wkg.median().rename("wkg_omr").reset_index()
        cohort = cohort.merge(wt, on="subject_id", how="left")
        cohort["weight_kg"] = cohort.weight_kg.fillna(cohort.pop("wkg_omr"))

    # ---- medications during the index admission --------------------------
    print("Extracting medications ...")
    rx = read_table(
        root, "hosp/prescriptions.csv.gz",
        usecols=["hadm_id", "drug", "dose_val_rx", "dose_unit_rx",
                 "doses_per_24_hrs"],
    )
    rx = rx[rx.hadm_id.isin(cohort.hadm_id)].copy()
    rx["drug_lc"] = rx.drug.astype(str).str.lower()

    for col, pat in MED_PATTERNS.items():
        on_drug = rx[rx.drug_lc.str.contains(pat, regex=True)]
        cohort[col] = cohort.hadm_id.isin(on_drug.hadm_id).astype(int)

    for col, pat in DIURETIC_PATTERNS.items():
        sub = rx[
            rx.drug_lc.str.contains(pat, regex=True)
            & rx.dose_unit_rx.astype(str).str.lower().eq("mg")
        ].copy()
        if sub.empty:
            cohort[col] = 0.0
            continue
        sub["daily_mg"] = (
            sub.dose_val_rx.map(first_dose_number)
            * sub.doses_per_24_hrs.fillna(1.0)
        )
        daily = (
            sub.groupby("hadm_id").daily_mg.max()
            .rename(col).reset_index()
        )
        cohort = cohort.merge(daily, on="hadm_id", how="left")
        cohort[col] = cohort[col].fillna(0.0)

    # ---- variables MIMIC structured data does not contain ----------------
    # NYHA class, LVEF and device status live in free-text notes and echo
    # reports, which the (demo) dataset does not include. Left empty so the
    # scoring step reports them as missing.
    for col in ["nyha_class", "lvef_percent", "ischemic_etiology",
                "dev_icd", "dev_biv_pacemaker", "dev_biv_icd"]:
        cohort[col] = None

    # Ischemic etiology CAN be inferred from coded diagnoses on any
    # admission (ischemic heart disease: ICD-9 410-414, ICD-10 I20-I25).
    icd = diagnoses.icd_code.astype(str)
    ihd = diagnoses[
        icd.str.startswith(("I20", "I21", "I22", "I23", "I24", "I25",
                            "410", "411", "412", "413", "414"))
    ]
    cohort["ischemic_etiology"] = cohort.subject_id.isin(ihd.subject_id).astype(int)

    # ---- outcome: death within 1 year of index admission -----------------
    cohort["dod"] = pd.to_datetime(cohort.dod)
    days = (cohort.dod - cohort.admittime).dt.days
    cohort["died"] = ((days.notna()) & (days <= CENSOR_DAYS)).astype(int)
    cohort["followup_days"] = days.where(
        cohort.died == 1, CENSOR_DAYS
    ).clip(lower=1)

    out_cols = (
        ["subject_id", "hadm_id", "age_years", "sex_male", "nyha_class",
         "lvef_percent", "ischemic_etiology", "systolic_bp_mmhg",
         "sodium_mmol_l", "cholesterol_mg_dl", "hemoglobin_g_dl",
         "lymphocytes_percent", "uric_acid_mg_dl", "weight_kg"]
        + list(DIURETIC_PATTERNS)
        + list(MED_PATTERNS)
        + ["dev_icd", "dev_biv_pacemaker", "dev_biv_icd",
           "followup_days", "died"]
    )
    cohort = cohort.rename(columns={"subject_id": "patient_id"})
    out_cols[0] = "patient_id"
    cohort[out_cols].to_csv(args.output_csv, index=False)
    print(
        f"Wrote {len(cohort)} patients to {args.output_csv} "
        f"({int(cohort.died.sum())} died within {CENSOR_DAYS} days)."
    )


if __name__ == "__main__":
    main()
