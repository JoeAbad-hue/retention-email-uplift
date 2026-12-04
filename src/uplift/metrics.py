"""Evaluation metrics for uplift models: Qini curve, AUUC and decile tables."""
from __future__ import annotations

import numpy as np
import pandas as pd


def qini_curve(y: np.ndarray, t: np.ndarray, score: np.ndarray, n_points: int = 100):
    """Return (fraction targeted, Qini value) pairs.

    Qini(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k), where customers are ranked by
    predicted uplift and k is the number targeted. It counts the incremental
    responders you would get by treating the top k customers.
    """
    y, t, score = map(np.asarray, (y, t, score))
    order = np.argsort(-score, kind="mergesort")
    y, t = y[order], t[order]
    nt = np.cumsum(t)
    nc = np.cumsum(1 - t)
    yt = np.cumsum(y * t)
    yc = np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = yt - np.where(nc > 0, yc * nt / nc, 0.0)
    idx = np.unique(np.linspace(0, len(y) - 1, n_points).astype(int))
    frac = (idx + 1) / len(y)
    return np.concatenate([[0], frac]), np.concatenate([[0], q[idx]])


def qini_coefficient(y, t, score) -> float:
    """Area between the model's Qini curve and the random-targeting line,
    normalised by the number of observations."""
    x, q = qini_curve(y, t, score, n_points=200)
    random_line = x * q[-1]
    return float(np.trapezoid(q - random_line, x)) / len(y) * 1000  # per 1,000 customers


def uplift_by_decile(y, t, score, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "t": t, "score": score})
    df["decile"] = pd.qcut(df["score"].rank(method="first", ascending=False), n_bins, labels=range(1, n_bins + 1))
    g = df.groupby("decile", observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "treated_rate": g.apply(lambda d: d.loc[d.t == 1, "y"].mean(), include_groups=False),
        "control_rate": g.apply(lambda d: d.loc[d.t == 0, "y"].mean(), include_groups=False),
        "mean_score": g["score"].mean(),
    })
    out["observed_uplift"] = out["treated_rate"] - out["control_rate"]
    return out


def diff_in_means(y, t, n_boot: int = 2000, seed: int = 0):
    """Average treatment effect with a bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    y, t = np.asarray(y), np.asarray(t)
    yt, yc = y[t == 1], y[t == 0]
    ate = yt.mean() - yc.mean()
    boots = np.array([
        rng.choice(yt, len(yt)).mean() - rng.choice(yc, len(yc)).mean() for _ in range(n_boot)
    ])
    return ate, np.percentile(boots, [2.5, 97.5])
