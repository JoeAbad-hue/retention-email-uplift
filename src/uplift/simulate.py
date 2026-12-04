"""Simulated data with the same schema as the Hillstrom MineThatData email test.

The real test randomised 64,000 customers into three arms (Mens E-Mail,
Womens E-Mail, No E-Mail). This module produces a dataset with the same
columns and roughly the same base rates, but with *known* individual
treatment effects. Because the true effect of the email on each customer is
stored alongside the observed outcome, every model in this repo can be scored
against the ground truth, which is impossible on real data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
HISTORY_BINS = [0, 100, 200, 350, 500, 750, 1000, np.inf]
HISTORY_LABELS = [
    "1) $0 - $100", "2) $100 - $200", "3) $200 - $350", "4) $350 - $500",
    "5) $500 - $750", "6) $750 - $1,000", "7) $1,000 +",
]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n: int = 64_000, seed: int = 2008) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    recency = rng.integers(1, 13, n)
    history = np.round(np.exp(rng.normal(5.0, 0.95, n)).clip(29.99, 3345.93), 2)
    mens = rng.binomial(1, 0.55, n)
    womens = np.where(mens == 1, rng.binomial(1, 0.40, n), 1)
    zip_code = rng.choice(["Urban", "Suburban", "Rural"], n, p=[0.40, 0.45, 0.15])
    newbie = rng.binomial(1, 0.50, n)
    channel = rng.choice(["Phone", "Web", "Multichannel"], n, p=[0.44, 0.44, 0.12])
    segment = rng.choice(ARMS, n)

    log_hist = np.log(history)
    web = (channel != "Phone").astype(float)
    recent = (recency <= 3).astype(float)

    # Baseline (no email) propensity to purchase within two weeks.
    base_logit = (
        -5.55 + 0.30 * (log_hist - 5) - 0.06 * (recency - 6)
        + 0.25 * web - 0.25 * newbie + 0.15 * (zip_code == "Rural")
    )

    # Heterogeneous effects on the logit scale.
    # Mens email: strong for recent mens buyers, mildly negative for lapsed newbies.
    tau_m_logit = (
        0.45 + 0.55 * mens * recent + 0.20 * mens + 0.15 * (log_hist - 5)
        - 0.70 * newbie * (recency >= 9)
    )
    # Womens email: works mainly for womens buyers on web channels.
    tau_w_logit = 0.10 + 0.45 * womens * (1 - mens) + 0.20 * web - 0.30 * newbie * (recency >= 9)

    p0 = _sigmoid(base_logit)
    pm = _sigmoid(base_logit + tau_m_logit)
    pw = _sigmoid(base_logit + tau_w_logit)

    p = np.select([segment == "Mens E-Mail", segment == "Womens E-Mail"], [pm, pw], p0)
    conversion = rng.binomial(1, p)

    # Visits: higher base rate, conversion only happens after a visit.
    visit_p = np.clip(_sigmoid(base_logit + 3.1 + 0.5 * (segment != "No E-Mail")), 0, 1)
    visit = np.maximum(conversion, rng.binomial(1, visit_p))

    spend = np.where(conversion == 1, np.round(np.exp(rng.normal(4.6, 0.5, n)), 2), 0.0)

    df = pd.DataFrame({
        "recency": recency,
        "history_segment": pd.cut(history, HISTORY_BINS, labels=HISTORY_LABELS, right=False).astype(str),
        "history": history,
        "mens": mens,
        "womens": womens,
        "zip_code": zip_code,
        "newbie": newbie,
        "channel": channel,
        "segment": segment,
        "visit": visit,
        "conversion": conversion,
        "spend": spend,
        # Ground truth, never used for fitting.
        "true_p_no_email": p0,
        "true_uplift_mens": pm - p0,
        "true_uplift_womens": pw - p0,
    })
    return df


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "data/email_test_simulated.csv"
    simulate().to_csv(out, index=False)
    print(f"wrote {out}")
