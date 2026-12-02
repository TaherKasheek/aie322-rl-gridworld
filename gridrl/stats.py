"""
Statistics for comparing methods across independent training runs.

The unit of analysis is ONE TRAINING RUN: each run is summarised by its mean
over the shared evaluation episodes, and methods are compared over these
per-run means (n = number of training seeds). Evaluation episodes inside one
run are not independent samples of the method's quality, so they are not
used as the sample size.

* ci95: mean and half-width of a 95% confidence interval (Student t).
* welch: Welch's unequal-variance t-test for the difference of two means,
  with the 95% CI of the difference.
* holm: Holm-Bonferroni adjustment for running several tests at once.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def ci95(values) -> tuple[float, float]:
    """Mean and 95% CI half-width (0 if all values are identical or n < 2)."""
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or np.allclose(x, x[0]):
        return float(x.mean()), 0.0
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(half)


def welch(a, b) -> dict:
    """Welch's t-test for mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    diff = a.mean() - b.mean()
    se = np.sqrt(va + vb)
    if se == 0:                                     # both groups constant
        return {"diff": float(diff), "ci_low": float(diff), "ci_high": float(diff),
                "t": float("inf") if diff else 0.0, "df": float("nan"), "p": 0.0 if diff else 1.0}
    df = (va + vb) ** 2 / ((va ** 2 / (len(a) - 1) if va else 0) + (vb ** 2 / (len(b) - 1) if vb else 0))
    t = diff / se
    p = 2 * stats.t.sf(abs(t), df)
    half = stats.t.ppf(0.975, df) * se
    return {"diff": float(diff), "ci_low": float(diff - half), "ci_high": float(diff + half),
            "t": float(t), "df": float(df), "p": float(p)}


def holm(pvalues) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()
