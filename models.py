"""Subject-level inference and transfer to held-out participants."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from subject import NAMES, T


def signflip(values, seed=2026):
    """Two-sided max statistic across the entire supplied test family."""
    x = np.asarray(values).reshape(len(values), -1)
    denom = np.sqrt((x * x).sum(0)).clip(min=1e-15)
    scores = abs(x.sum(0)) / denom
    rng = np.random.default_rng(seed)
    maxima = np.concatenate(
        [
            np.max(abs(rng.choice([-1, 1], (500, len(x))) @ x) / denom, axis=1)
            for _ in range(20)
        ]
    )
    return ((1 + (maxima[:, None] >= scores - 1e-12).sum(0)) / 10001).reshape(
        values.shape[1:]
    )


def scalp(ev, out):
    diff = ev[:, 0] - ev[:, 1]
    bins = np.stack(
        [diff[:, :, (T >= i / 10) & (T < (i + 1) / 10)].mean(2) for i in range(1, 6)],
        axis=1,
    )
    p = signflip(bins)
    pd.DataFrame(
        {
            "start_ms": np.repeat(np.arange(100, 600, 100), 64),
            "sensor": NAMES * 5,
            "mean_uv": bins.mean(0).ravel(),
            "p_fwer": p.ravel(),
        }
    ).to_csv(out / "scalp.csv", index=False)
    return p < 0.05


def estimate(x):
    avg = x.mean()
    ci = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x)
    return avg, avg - ci, avg + ci


def regress(df, out):
    import statsmodels.formula.api as smf

    df = df[["subject", "heart", "rr", "ecg", "hep", "block", "pre_ica"]].copy()
    for c in ["rr", "ecg", "block"]:
        df[c] = df.groupby("subject")[c].transform(lambda x: (x - x.mean()) / x.std())
    forms = ["heart", "heart + rr", "heart + rr + ecg", "heart * rr + ecg + block"]
    rows = []
    for i, form in enumerate(forms):
        fit = smf.ols("hep ~ C(subject) + " + form, df).fit(
            cov_type="cluster", cov_kwds={"groups": df.subject}, use_t=True
        )
        for term in ["heart", "rr", "ecg", "heart:rr", "block"]:
            if term in fit.params:
                lo, hi = fit.conf_int().loc[term]
                rows.append([i + 1, term, fit.params[term], lo, hi, fit.pvalues[term]])
    results = pd.DataFrame(rows, columns=["model", "term", "beta", "lo", "hi", "p"])
    results.to_csv(out / "models.csv", index=False)
    fit = smf.mixedlm(
        "hep ~ heart * rr + ecg + block", df, groups=df.subject, re_formula="1 + heart"
    ).fit(reml=True, method=["powell", "lbfgs"])
    (out / "mixed_model.txt").write_text(
        str(fit.summary())
        + "\nRandom intercept and attention slope. Check boundary estimates before interpretation.\n"
    )
    return results


def decode(df, out):
    # Aggregate within block to avoid counting correlated beats as separate test cases.
    d = (
        df.copy()
        .groupby(["subject", "block", "heart"], as_index=False)
        .mean(numeric_only=True)
    )
    y = d.heart.to_numpy()
    groups = d.subject.to_numpy()
    windows = [d[[f"{ch}_{j}" for ch in NAMES]].to_numpy() for j in range(5)]
    ecg = d[["rr"] + [f"ecg{i}" for i in range(5)]].to_numpy()
    scores = []
    for tr, te in LeaveOneGroupOut().split(ecg, y, groups):
        if len(set(y[te])) < 2:
            raise ValueError("Missing test condition")

        def predict(x, tests, tr=tr, te=te):
            m = make_pipeline(
                StandardScaler(),
                LogisticRegression(alpha=10, class_weight="balanced", max_iter=1000),
            )
            m.fit(x[tr], y[tr])
            return [roc_auc_score(y[te], m.decision_function(z[te])) for z in tests]

        scores.append(
            [
                groups[te[0]],
                *predict(ecg, [ecg]),
                *predict(np.hstack(windows), [np.hstack(windows)]),
                *[a for w in windows for a in predict(w, windows)],
            ]
        )
    auc = pd.DataFrame(
        scores,
        columns=["subject", "ECG", "EEG"]
        + [f"train{i}_test{j}" for i in range(5) for j in range(5)],
    )
    auc.to_csv(out / "decoding.csv", index=False)
    return auc
