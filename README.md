# Seattle Heart Failure Model — ready-to-run Apptainer container

This repository lets you estimate survival for heart-failure patients with the
**Seattle Heart Failure Model** (SHFM; Levy *et al.*, *Circulation* 2006) on
**your own data**, without installing Python or any libraries. Everything the
model needs is packed into a single container file, `shfm.sif`, that runs with
[Apptainer](https://apptainer.org/) (formerly Singularity), the container
system available on most university and hospital computing clusters.

You do **not** need to be a programmer to use it. If you can open a terminal
and copy-paste commands, you can run this model.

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

* Your patient data in a spreadsheet saved as a **CSV file** — one row per
  patient. Step 3 explains the columns, and the container can generate a
  ready-made template for you.

## 2. Get the container

The container image is stored in this repository with **Git LFS** (a Git
extension for large files). Clone with:

```bash
git lfs install          # one-time setup on your machine
git clone https://github.com/<your-username>/shfm-apptainer.git
cd shfm-apptainer
```

Check the download worked — this should print roughly 100–200 MB, not a few KB:

```bash
ls -lh shfm.sif
```

(If `shfm.sif` is tiny, Git LFS is not installed; run `git lfs install`
followed by `git lfs pull`.)

No `git` on your machine? You can also download `shfm.sif` directly from the
repository's **Releases** page or via the "Download" button on the file in the
GitHub web interface.

## 3. Prepare your input file

Ask the container to write a template:

```bash
apptainer run shfm.sif template my_patients.csv
```

Open `my_patients.csv` in Excel/LibreOffice, look at the example row, then
fill in **one row per patient** and save (keep CSV format). A filled-in
example with five fictional patients (including some deliberately missing
values) is provided in `examples/example_patients.csv` — try scoring it
first to see what the output looks like. The columns are:

| Column | Meaning | Units / values |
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
| `followup_days`, `died` | *Optional* — only needed for Step 5 | days; 1 = died |

**Don't have a value? Leave the cell empty.** The model will still run — and
will tell you exactly what was missing (see Step 4).

## 4. Score your patients

```bash
apptainer run shfm.sif score my_patients.csv my_results.csv
```

Two things happen:

1. **A missing-data report is printed.** It lists every model input that was
   absent — both columns missing from your file entirely and individual empty
   cells — and states exactly what value was assumed instead (medications are
   assumed "not taking"; lab values use the median of your own cohort). Each
   affected patient is also flagged in the `missing_fields` column of the
   results, so you know which predictions to treat with caution.
2. **`my_results.csv` is written**, with these new columns per patient:
   `shfm_score`, `survival_1yr`, `survival_2yr`, `survival_5yr`,
   `mean_life_expectancy_years`, `n_missing`, `missing_fields`.

If you prefer that incomplete patients are *not* scored at all, add
`--strict`:

```bash
apptainer run shfm.sif score my_patients.csv my_results.csv --strict
```

## 5. Evaluate the model on your data (optional)

If you know what actually happened to your patients, fill the two outcome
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

## 6. Worked example: the MIMIC-IV demo dataset

The container can also build an input file straight from a
[MIMIC-IV](https://physionet.org/content/mimic-iv-demo/2.2/) directory
(the freely available 100-patient demo, or the full credentialed dataset):

```bash
# download the open demo dataset (~16 MB)
wget -r -N -c -np https://physionet.org/files/mimic-iv-demo/2.2/

apptainer run shfm.sif extract-mimic physionet.org/files/mimic-iv-demo/2.2 mimic_input.csv
apptainer run shfm.sif score        mimic_input.csv mimic_scored.csv
apptainer run shfm.sif evaluate     mimic_scored.csv
```

Result on the demo (24 heart-failure patients, 7 deaths within 1 year):
C-index 0.56; observed 1-year survival 70.8% vs. 77.0% mean predicted. Note
what the missing-data report shows: NYHA class, ejection fraction and device
status are *not present anywhere* in MIMIC-IV's structured tables (they live
in clinical notes), so all 24 predictions rely on population defaults for
those inputs — a good illustration of why the report matters. With only 24
patients, the evaluation numbers themselves carry wide uncertainty; the
example demonstrates the workflow, not the model's true performance.

## 7. What is inside the container?

* `src/shfm.py` — the SHFM equation exactly as published (all coefficients
  are documented in the file header, with the derivation of each term);
* `src/extract_mimic.py` — MIMIC-IV → model-input converter;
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

## Troubleshooting

| Symptom | Fix |
|---|---|
| `apptainer: command not found` | Ask IT to install Apptainer, or try `singularity` |
| `apptainer build` refuses (no user namespaces) | `bash scripts/build_unprivileged.sh` (see Section 7) |
| `shfm.sif` is only a few KB | `git lfs install && git lfs pull` |
| "FATAL: could not open image" | The file is an LFS pointer — same fix as above |
| My data is on a different disk | Add `--bind /path/to/data` after `apptainer run` |
| Predictions look implausible | Read the missing-data report — key inputs were probably imputed; check units in the table above |

## References

* Levy WC, Mozaffarian D, Linker DT, *et al.* The Seattle Heart Failure
  Model: prediction of survival in heart failure. *Circulation*
  2006;113(11):1424-33. doi:[10.1161/CIRCULATIONAHA.105.584102](https://doi.org/10.1161/CIRCULATIONAHA.105.584102)
* Johnson A, Bulgarelli L, Pollard T, *et al.* MIMIC-IV Clinical Database
  Demo (version 2.2). *PhysioNet* 2023. doi:[10.13026/dp1f-ex47](https://doi.org/10.13026/dp1f-ex47)

The MIMIC-IV demo data itself is **not** included in this repository —
download it from PhysioNet with the command in Step 6.

## License

Code and container: MIT License (see `LICENSE`). The SHFM equation is from
the published literature cited above.
