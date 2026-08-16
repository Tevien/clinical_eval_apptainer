# Seattle Heart Failure Model — ready-to-run Apptainer container

This repository lets you estimate survival for heart-failure patients with the
**Seattle Heart Failure Model** (SHFM; Levy *et al.*, *Circulation* 2006) on
**your own data**, without installing Python or any libraries. Everything the
model needs is packed into a single container file, `shfm.sif`, that runs with
[Apptainer](https://apptainer.org/) (formerly Singularity), the container
system available on most university and hospital computing clusters.

You do **not** need to be a programmer to use it. If you can open a terminal
and copy-paste commands, you can run this model. You bring one thing: a CSV
file (a spreadsheet export) with one row per patient.

> ⚠️ **Research use only.** This implementation is for research and teaching.
> It must not be used to make decisions about the care of real patients.

---

## 1. What you need

* A Linux machine (e.g. your institution's computing cluster) with Apptainer
  installed. Check by typing:

  ```bash
  apptainer --version
  ```

  If you see a version number, you are ready. If not, ask your IT department —
  the phrase "please enable Apptainer" is usually enough. (If your cluster has
  the older `singularity` command instead, simply write `singularity` wherever
  this guide says `apptainer`.)

* Your patient data as a **CSV file**, one row per patient. Your columns can
  be named anything — you will declare what they mean in a small mapping file
  (Step 3).

## 2. Get the container

The container image is stored in this repository with **Git LFS** (a Git
extension for large files). Clone with:

```bash
git lfs install          # one-time setup on your machine
git clone https://github.com/Tevien/clinical_eval_apptainer.git
cd clinical_eval_apptainer
```

Check the download worked — this should print roughly 100 MB, not a few KB:

```bash
ls -lh shfm.sif
```

(If `shfm.sif` is tiny, Git LFS is not installed; run `git lfs install`
followed by `git lfs pull`.)

No `git` on your machine? You can also download `shfm.sif` directly from the
repository's **Releases** page or via the "Download" button on the file in the
GitHub web interface.

## 3. Tell the model what your columns are called

The model needs the inputs below. Your file almost certainly uses different
column names — that is fine. Copy `examples/dummy_mapping.csv`, keep the
first column exactly as it is, and put **your** column names in the second
column (delete lines for data you don't have):

```csv
model_column,your_column
age_years,Age
sex_male,Sex
systolic_bp_mmhg,SysBP
...
```

The model inputs, with the units your data must be in:

| `model_column` | Meaning | Units / values |
|---|---|---|
| `patient_id` | Any identifier you like | text |
| `age_years` | Age | years |
| `sex_male` | Sex | 1 = male, 0 = female (M/F also accepted) |
| `nyha_class` | NYHA functional class | 1–4 |
| `lvef_percent` | LV ejection fraction | % |
| `ischemic_etiology` | Ischemic cause of HF | 1 = yes, 0 = no |
| `systolic_bp_mmhg` | Systolic blood pressure | mmHg |
| `sodium_mmol_l` | Serum sodium | mmol/L |
| `cholesterol_mg_dl` | Total cholesterol | mg/dL (mmol/L × 38.67) |
| `hemoglobin_g_dl` | Hemoglobin | g/dL |
| `lymphocytes_percent` | Lymphocytes | % of white cells |
| `uric_acid_mg_dl` | Uric acid | mg/dL (µmol/L ÷ 59.48) |
| `weight_kg` | Body weight | kg |
| `furosemide_mg_per_day` … `hctz_mg_per_day` | Total daily dose of each diuretic | mg/day (0 if not taking) |
| `med_acei`, `med_arb`, `med_beta_blocker`, `med_statin`, `med_allopurinol`, `med_k_sparing_diuretic` | Is the patient on this drug class? | 1 = yes, 0 = no |
| `dev_icd`, `dev_biv_pacemaker`, `dev_biv_icd` | Implanted device? | 1 = yes, 0 = no |
| `followup_days`, `died` | *Optional* — only needed for Step 6 | days; 1 = died |

**Don't have a value? Leave the cell empty** (or omit the whole column). The
model will still run — and will tell you exactly what was missing.

## 4. Check your file before scoring

```bash
apptainer run shfm.sif validate my_patients.csv --mapping my_mapping.csv
```

This scores nothing; it just inspects your file and reports, in plain
language:

* which model inputs it found, and which are **missing entirely**;
* which cells are empty, and how each gap would be filled;
* values it cannot understand (e.g. text where a number should be);
* values outside a plausible clinical range — the classic sign of a **unit
  mix-up** (e.g. sodium in mEq vs. mmol, cholesterol in mmol/L);
* whether the outcome columns needed for Step 6 are present.

It ends with a clear verdict: complete / scoreable-with-gaps / not usable.
Iterate on your mapping file until the check looks right.

## 5. Score your patients

```bash
apptainer run shfm.sif score my_patients.csv my_results.csv --mapping my_mapping.csv
```

Two things happen:

1. **A missing-data report is printed** — every model input that was absent,
   and exactly what was assumed instead (medications are assumed "not
   taking"; lab values use the median of your own cohort). Each affected
   patient is flagged in the `missing_fields` column of the results, so you
   know which predictions to treat with caution.
2. **`my_results.csv` is written**, with these new columns per patient:
   `shfm_score`, `survival_1yr`, `survival_2yr`, `survival_5yr`,
   `mean_life_expectancy_years`, `n_missing`, `missing_fields`.

If you prefer that incomplete patients are *not* scored at all, add
`--strict`.

## 6. Evaluate the model on your data (optional)

If you know what actually happened to your patients, map the two outcome
columns — `followup_days` (days from baseline until death or last contact)
and `died` (1/0) — and run:

```bash
apptainer run shfm.sif evaluate my_results.csv
```

This prints, in plain language:

* **Harrell's C-index** — how well the model *ranks* your patients by risk
  (0.5 = coin flip, 1.0 = perfect);
* **Calibration** — observed 1-year survival (Kaplan–Meier) next to the
  model's mean prediction, overall and by risk tertile.

## Try it first with the built-in dummy data

`examples/dummy_patients.csv` contains **10 entirely fictional patients**
with hospital-style column names (`Age`, `SysBP`, `Hb`, …) and a few missing
values — exactly the situation you will be in with real data.
`examples/dummy_mapping.csv` is the mapping file that goes with it. Run the
whole workflow in under a minute:

```bash
apptainer run shfm.sif validate examples/dummy_patients.csv --mapping examples/dummy_mapping.csv
apptainer run shfm.sif score    examples/dummy_patients.csv dummy_results.csv --mapping examples/dummy_mapping.csv
apptainer run shfm.sif evaluate dummy_results.csv
```

Then open `dummy_results.csv` in a spreadsheet and look at the predicted
survival and `missing_fields` columns.

## What is inside the container?

* `src/shfm.py` — the SHFM equation exactly as published (all coefficients
  are documented in the file header), plus the input validation and
  column-mapping logic;
* `src/evaluate.py` — C-index and calibration;
* Python 3.12 + pandas, and nothing else.

Rebuild the image yourself anytime (requires Apptainer ≥ 1.1):

```bash
apptainer build shfm.sif Apptainer.def
```

On some hardened clusters this fails with `FATAL: ... requires either a
suid installation or unprivileged user namespaces`. In that case use the
fully-unprivileged build script instead, which produces the same image:

```bash
bash scripts/build_unprivileged.sh
```

During development the implementation was additionally exercised on the
open [MIMIC-IV demo dataset](https://doi.org/10.13026/dp1f-ex47) (24
heart-failure patients); the extraction code for that experiment is
preserved in this repository's git history.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `apptainer: command not found` | Ask IT to install Apptainer, or try `singularity` |
| `shfm.sif` is only a few KB | `git lfs install && git lfs pull` |
| "FATAL: could not open image" | The file is an LFS pointer — same fix as above |
| "no model input columns were recognised" | Your mapping file's second column doesn't match your CSV header — compare them character by character |
| My data is on a different disk | Add `--bind /path/to/data` after `apptainer run` |
| Predictions look implausible | Run `validate` — key inputs were probably imputed or a unit is off |
| `apptainer build` refuses (no user namespaces) | `bash scripts/build_unprivileged.sh` |

## References

* Levy WC, Mozaffarian D, Linker DT, *et al.* The Seattle Heart Failure
  Model: prediction of survival in heart failure. *Circulation*
  2006;113(11):1424-33. doi:[10.1161/CIRCULATIONAHA.105.584102](https://doi.org/10.1161/CIRCULATIONAHA.105.584102)
* Johnson A, Bulgarelli L, Pollard T, *et al.* MIMIC-IV Clinical Database
  Demo (version 2.2). *PhysioNet* 2023. doi:[10.13026/dp1f-ex47](https://doi.org/10.13026/dp1f-ex47)

## License

Code and container: MIT License (see `LICENSE`). The SHFM equation is from
the published literature cited above. All example data in `examples/` is
fully synthetic — no real patient data anywhere in this repository.
