"""Recompute the frozen sample without changing published results."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from models import decode, estimate, regress, scalp, signflip
from subject import DATA, ROI, WIN, WORK, subjects


def amplitudes(ids):
    ev = np.stack([np.load(WORK / f"{s}.npz")["evoked"] for s in ids])
    contrast = (ev[:, 0] - ev[:, 1])[:, ROI][:, :, WIN].mean((1, 2))
    return ev, contrast


def run(controls_only):
    out = Path("recomputed")
    out.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    controls = subjects()
    if len(controls) != 40:
        raise ValueError("Expected 40 public controls")
    table = pd.read_csv(DATA / "participants.tsv", sep="\t")
    patients = (
        []
        if controls_only
        else table.loc[table.group == "FND Patient", "participant_id"].tolist()[:21]
    )
    if not controls_only and len(patients) != 21:
        raise ValueError("Missing FND records")
    ids = controls + patients
    for s in ids:
        if not all(
            (WORK / f"{s}.{suffix}").exists() for suffix in ["npz", "csv", "qc.csv"]
        ):
            subprocess.run([sys.executable, "subject.py", s], check=True)
    qc = pd.concat([pd.read_csv(WORK / f"{s}.qc.csv") for s in ids], ignore_index=True)
    qc["cohort"] = np.where(qc.subject.isin(patients), "FND", "Control")
    qc.to_csv(out / "qc.csv", index=False)
    valid = qc.loc[qc.include, "subject"]
    keep = valid[valid.isin(controls)].tolist()
    ev, d = amplitudes(keep)
    df = pd.concat([pd.read_csv(WORK / f"{s}.csv") for s in keep], ignore_index=True)
    df["bpm"] = 60 / df.rr
    means = df.groupby(["subject", "heart"])[
        ["bpm", "rr", "ecg", "hep", "pre_ica"]
    ].mean()
    means.to_csv(out / "participant_means.csv")
    paired = means.hep.unstack()
    np.testing.assert_allclose(d, paired.loc[keep, 1] - paired.loc[keep, 0], atol=1e-8)
    print(
        "Controls, beats, mean and 95% CI, p", len(d), len(df), estimate(d), signflip(d)
    )
    original = qc.loc[
        (qc.cohort == "Control")
        & (qc.precision >= 0.85)
        & (qc.recall >= 0.90)
        & (qc.agreement >= 0.99)
        & (qc.heart >= 60)
        & (qc.sound >= 60),
        "subject",
    ].tolist()
    print("Full-record precision screen", len(original), amplitudes(original)[1].mean())
    scalp(ev, out)
    regress(df, out)
    auc = decode(df, out)
    print(auc[["EEG", "ECG"]].mean())
    if patients:
        _, p = amplitudes(valid[valid.isin(patients)].tolist())
        ci = stats.ttest_ind(p, d, equal_var=False).confidence_interval()
        print(
            "FND sample, FND minus control contrast, 95% CI",
            len(p),
            p.mean() - d.mean(),
            ci,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-only", action="store_true")
    run(parser.parse_args().controls_only)
