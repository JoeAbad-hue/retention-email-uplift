# Who buys *because of* a retention email?

Most retention emails go to everyone. Some of those customers would have bought anyway, so they collect a discount they didn't need. A few buy *less* after the email ("sleeping dogs"). This project ranks customers by the **causal effect** of the email on them, not by how likely they are to buy, and then works out where to stop sending.

> **About the data.** `src/uplift/simulate.py` generates the data. It has the same columns, three-arm design and roughly the same base rates as the public Hillstrom MineThatData email test (64,000 customers). Because it is simulated, every customer's true treatment effect is known. That lets the repo check each model against the ground truth, which you can't do on real data. To run the same code on the real file, replace the simulated CSV with it and drop the `true_*` columns.

## Headline results

| | |
|---|---|
| Randomisation check | Largest standardised mean difference between arms is 0.017 |
| Mens E-Mail average lift in purchase rate | +0.37 pp (95% CI 0.22 to 0.53) on a 0.46% base |
| Best uplift learner | S-learner (gradient boosting): Qini 0.19 per 1,000 customers, correlation 0.64 with the true effect |
| Best targeting depth | Email the top **35%** by predicted uplift |
| Profit per 100k customers | **$2,250** at the top 35%, versus $355 for emailing everyone (the best possible is $3,130) |
| Sleeping dogs | 12.6% of customers have a negative true effect. In the model's bottom decile the share rises to 40% |

![Qini curves](reports/figures/qini_curves.png)

![Profit by targeting depth](reports/figures/profit_curve.png)

The full tables are in [`reports/results.md`](reports/results.md).

## What the analysis does

1. **Randomisation check**: standardised mean differences on every covariate across the three arms.
2. **Average effects**: lift in visits, purchases and spend per arm, with bootstrap confidence intervals.
3. **Uplift models**, fitted on half of the Mens E-Mail and No E-Mail customers and scored on the other half:
   - S-learner: one model, with treatment as a feature
   - T-learner: separate treated and control models
   - Class transformation (Jaskowski & Jaroszewicz, 2012), reweighted for unequal arms
4. **Evaluation**: Qini curves and coefficients, uplift by decile, and correlation with the true effect.
5. **Policy**: profit at each targeting depth. Each emailed customer contributes the margin on the extra purchases, minus a 15% discount redeemed on *every* purchase by an emailed customer, minus the send cost.

## Lessons from the run

- **Purchases are rare (under 1%), so the observed uplift per decile is noisy** (see `reports/figures/uplift_by_decile.png`). The true-effect line shows the ranking works even where the observed bars jump around. On real data, use visits as a denser proxy outcome or pool several campaigns.
- **Class transformation scores a good Qini but correlates poorly with the true effect.** It ranks customers fairly well but gets the size of each effect badly wrong. So use it for ranking only, never to estimate incremental revenue.
- **The discount drives the targeting decision.** Without it, emailing everyone looks almost free. With it, every customer who would have bought anyway costs money.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_analysis.py   # about 5 seconds; writes data/, reports/figures/, reports/results.md
python -m pytest -q
```

## Layout

```
src/uplift/simulate.py   data generator with known effects
src/uplift/models.py     S-learner, T-learner, class transformation
src/uplift/metrics.py    Qini curve, Qini coefficient, decile table, bootstrap ATE
scripts/run_analysis.py  end-to-end pipeline
tests/                   unit tests, including recovery of the simulated effects
```
