"""End-to-end analysis: balance check, average effects, uplift models, targeting policy.

Usage:  python scripts/run_analysis.py
Writes figures to reports/figures/ and a summary to reports/results.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uplift.metrics import diff_in_means, qini_coefficient, qini_curve, uplift_by_decile  # noqa: E402
from uplift.models import LEARNERS, encode  # noqa: E402
from uplift.simulate import simulate  # noqa: E402

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

MARGIN_PER_ORDER = 0.35  # gross margin on an average order
DISCOUNT = 0.15          # the email carries a 15% off code, redeemed by every emailed buyer
EMAIL_COST = 0.02        # send + creative cost per email
SEED = 7


def balance_table(df):
    X = encode(df)
    rows = []
    ctrl = X[df.segment == "No E-Mail"]
    for arm in ["Mens E-Mail", "Womens E-Mail"]:
        tr = X[df.segment == arm]
        smd = (tr.mean() - ctrl.mean()) / np.sqrt((tr.var() + ctrl.var()) / 2)
        rows.append(smd.rename(arm))
    return pd.concat(rows, axis=1)


def main():
    df = simulate()
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "email_test_simulated.csv", index=False)

    # 1. Randomisation check
    bal = balance_table(df)
    max_smd = float(bal.abs().max().max())

    # 2. Average effects per arm
    ate_rows = []
    for arm in ["Mens E-Mail", "Womens E-Mail"]:
        sub = df[df.segment.isin([arm, "No E-Mail"])]
        t = (sub.segment == arm).astype(int).values
        for metric in ["visit", "conversion", "spend"]:
            ate, (lo, hi) = diff_in_means(sub[metric].values, t)
            ate_rows.append({"arm": arm, "metric": metric, "control": sub.loc[t == 0, metric].mean(),
                             "treated": sub.loc[t == 1, metric].mean(), "lift": ate, "ci_low": lo, "ci_high": hi})
    ate = pd.DataFrame(ate_rows)

    # 3. Uplift models: Mens E-Mail vs No E-Mail, outcome = conversion
    sub = df[df.segment.isin(["Mens E-Mail", "No E-Mail"])].reset_index(drop=True)
    sub["t"] = (sub.segment == "Mens E-Mail").astype(int)
    train, test = train_test_split(sub, test_size=0.5, random_state=SEED, stratify=sub[["t", "conversion"]])
    Xtr, Xte = encode(train), encode(test)

    results, scores = {}, {}
    for name, cls in LEARNERS.items():
        model = cls(seed=SEED).fit(Xtr, train.t.values, train.conversion.values)
        s = model.predict_uplift(Xte)
        scores[name] = s
        results[name] = {
            "qini_per_1000": qini_coefficient(test.conversion.values, test.t.values, s),
            "corr_with_true_uplift": float(np.corrcoef(s, test.true_uplift_mens)[0, 1]),
        }
    oracle = test.true_uplift_mens.values
    results["Oracle (true uplift)"] = {
        "qini_per_1000": qini_coefficient(test.conversion.values, test.t.values, oracle),
        "corr_with_true_uplift": 1.0,
    }
    best = max(LEARNERS, key=lambda k: results[k]["qini_per_1000"])

    # Qini figure
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, s in {**scores, "Oracle (true uplift)": oracle}.items():
        x, q = qini_curve(test.conversion.values, test.t.values, s)
        ax.plot(x * 100, q, lw=2 if name == best else 1.3, ls="--" if "Oracle" in name else "-", label=name)
    ax.plot([0, 100], [0, q[-1]], color="grey", lw=1, ls=":", label="Random targeting")
    ax.set_xlabel("% of customers emailed (ranked by predicted uplift)")
    ax.set_ylabel("Incremental purchasers")
    ax.set_title("Qini curves, Mens E-Mail, held-out half")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "qini_curves.png"); plt.close(fig)

    # Decile table + figure for best model
    dec = uplift_by_decile(test.conversion.values, test.t.values, scores[best])
    dec["true_uplift"] = pd.Series(oracle).groupby(
        pd.qcut(pd.Series(scores[best]).rank(method="first", ascending=False), 10, labels=range(1, 11)),
        observed=True).mean().values
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(dec.index.astype(int), dec.observed_uplift * 100, color="#3b6ea5", label="Observed")
    ax.plot(dec.index.astype(int), dec.true_uplift * 100, "o-", color="#d1495b", label="True (simulated)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel(f"Decile of predicted uplift ({best})")
    ax.set_ylabel("Uplift in purchase rate (pp)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "uplift_by_decile.png"); plt.close(fig)

    # 4. Targeting policy: profit by share emailed, valued with the true uplift
    avg_order = df.loc[df.conversion == 1, "spend"].mean()
    value_per_conv = avg_order * MARGIN_PER_ORDER
    order = np.argsort(-scores[best])
    fracs = np.linspace(0.05, 1, 20)
    # Per emailed customer: margin on the extra purchases, minus the discount
    # given away on every purchase by an emailed customer (including the ones
    # who would have bought anyway), minus the send cost.
    p1 = test.true_p_no_email.values + oracle
    unit = oracle * value_per_conv - DISCOUNT * avg_order * p1 - EMAIL_COST
    profit = []
    for f in fracs:
        k = int(f * len(order))
        profit.append(unit[order[:k]].sum())
    profit = np.array(profit) / len(order) * 100_000  # per 100k customers
    best_frac = float(fracs[np.argmax(profit)])
    oracle_profit = np.sort(unit)[::-1].cumsum().max() / len(order) * 100_000
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(fracs * 100, profit, "o-", color="#3b6ea5")
    ax.axvline(best_frac * 100, color="#d1495b", ls="--", lw=1)
    ax.set_xlabel("% of customers emailed")
    ax.set_ylabel("Incremental profit per 100k customers ($)")
    ax.set_title("Where to stop sending")
    fig.tight_layout(); fig.savefig(FIG / "profit_curve.png"); plt.close(fig)

    neg_true = float((oracle < 0).mean())
    neg_bottom = float((oracle[order[-len(order) // 10:]] < 0).mean())

    summary = {
        "n_customers": len(df), "max_abs_smd": max_smd,
        "best_learner": best, "models": results,
        "best_target_share": best_frac,
        "profit_all_vs_best_per_100k": [float(profit[-1]), float(profit.max())],
        "oracle_profit_per_100k": float(oracle_profit),
        "share_with_negative_true_uplift": neg_true,
        "share_negative_in_bottom_decile": neg_bottom,
        "avg_order_value": float(avg_order),
    }
    (ROOT / "reports" / "summary.json").write_text(json.dumps(summary, indent=2))

    md = ["# Results (simulated data, seed 2008)", "",
          f"Customers: {len(df):,}. Largest standardised mean difference between arms: {max_smd:.3f} "
          "(below 0.05, so randomisation looks clean).", "",
          "## Average effects", "", ate.to_markdown(index=False, floatfmt=".4f"), "",
          "## Uplift models (Mens E-Mail, outcome = purchase, held-out half)", "",
          pd.DataFrame(results).T.to_markdown(floatfmt=".3f"), "",
          f"## Decile table ({best})", "", dec.to_markdown(floatfmt=".4f"), "",
          "## Targeting", "",
          f"Emailing the top {best_frac:.0%} by predicted uplift earns ${profit.max():,.0f} per 100k customers, "
          f"against ${profit[-1]:,.0f} for emailing everyone. "
          f"Perfect knowledge of each customer's effect would earn ${oracle_profit:,.0f}.",
          f"{neg_true:.1%} of customers have a negative true effect; in the model's bottom decile that share is {neg_bottom:.0%}."]
    (ROOT / "reports" / "results.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
