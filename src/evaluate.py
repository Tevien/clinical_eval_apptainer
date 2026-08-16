#!/usr/bin/env python3
"""Evaluate SHFM predictions against observed survival.

Input: the scored CSV produced by `shfm.py`, which must additionally
contain two outcome columns:

    followup_days  - days from baseline to death or last follow-up
    died           - 1 if the patient died at `followup_days`, else 0

Reports:
    * Harrell's concordance index (discrimination, censoring-aware)
    * observed survival at 1 year (Kaplan-Meier) vs mean predicted
    * calibration by predicted-risk tertile
"""

import argparse
import sys

import pandas as pd

HORIZON_DAYS = 365


def harrell_c(time, event, risk):
    """Harrell's C. `risk` = higher means expected earlier death."""
    concordant = 0.0
    comparable = 0
    n = len(time)
    for i in range(n):
        if not event[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            # patient i died at time[i]; j survived beyond it (or died later)
            if time[j] > time[i] or (time[j] == time[i] and not event[j]):
                comparable += 1
                if risk[i] > risk[j]:
                    concordant += 1.0
                elif risk[i] == risk[j]:
                    concordant += 0.5
    if comparable == 0:
        return float("nan"), 0
    return concordant / comparable, comparable


def km_survival_at(time, event, horizon):
    """Kaplan-Meier estimate of S(horizon)."""
    df = pd.DataFrame({"t": time, "e": event}).sort_values("t")
    at_risk = len(df)
    surv = 1.0
    for t, grp in df.groupby("t"):
        if t > horizon:
            break
        deaths = int(grp.e.sum())
        if deaths and at_risk:
            surv *= 1.0 - deaths / at_risk
        at_risk -= len(grp)
    return surv


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Evaluate SHFM predictions against observed outcomes."
    )
    ap.add_argument("scored_csv", help="output of the scoring step")
    ap.add_argument("--time-col", default="followup_days")
    ap.add_argument("--event-col", default="died")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.scored_csv)
    for col in ("shfm_score", args.time_col, args.event_col):
        if col not in df.columns:
            sys.exit(
                f"Column '{col}' not found in {args.scored_csv}. "
                "Score the file first and include outcome columns "
                f"'{args.time_col}' and '{args.event_col}'."
            )

    df = df.dropna(subset=["shfm_score", args.time_col, args.event_col]).copy()
    if len(df) < 10:
        sys.exit(
            f"Only {len(df)} patients have a score plus outcome data - "
            "too few to evaluate."
        )
    t = df[args.time_col].astype(float).tolist()
    e = df[args.event_col].astype(int).tolist()
    risk = df["shfm_score"].astype(float).tolist()

    n_deaths = sum(e)
    print("=" * 64)
    print("SHFM evaluation")
    print("=" * 64)
    print(f"Patients evaluated : {len(df)}")
    print(f"Deaths observed    : {n_deaths} "
          f"({n_deaths / len(df):.1%} within follow-up)")

    c, pairs = harrell_c(t, e, risk)
    print(f"\nDiscrimination")
    print(f"  Harrell's C-index : {c:.3f}   "
          f"({pairs} comparable patient pairs)")
    print("  (0.5 = no better than chance, 1.0 = perfect ranking)")

    obs = km_survival_at(t, e, HORIZON_DAYS)
    pred = df["survival_1yr"].mean()
    print(f"\nCalibration at 1 year")
    print(f"  Observed survival (Kaplan-Meier) : {obs:.1%}")
    print(f"  Mean predicted survival (SHFM)   : {pred:.1%}")

    df["tertile"] = pd.qcut(df.shfm_score, 3, labels=["low", "medium", "high"])
    print(f"\n  By predicted-risk group:")
    print(f"  {'group':<8}{'n':>4}{'predicted S(1y)':>18}{'observed S(1y)':>17}")
    for name, grp in df.groupby("tertile", observed=True):
        og = km_survival_at(
            grp[args.time_col].tolist(), grp[args.event_col].tolist(),
            HORIZON_DAYS,
        )
        print(
            f"  {name:<8}{len(grp):>4}{grp.survival_1yr.mean():>17.1%}"
            f"{og:>17.1%}"
        )

    n_flagged = int((df.get("n_missing", pd.Series([0] * len(df))) > 0).sum())
    if n_flagged:
        print(
            f"\nNote: {n_flagged}/{len(df)} patients had missing model "
            "inputs (see `missing_fields` column); their predictions rely "
            "on imputed values."
        )
    print("=" * 64)


if __name__ == "__main__":
    main()
