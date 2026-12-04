# Results (simulated data, seed 2008)

Customers: 64,000. Largest standardised mean difference between arms: 0.017 (below 0.05, so randomisation looks clean).

## Average effects

| arm           | metric     |   control |   treated |   lift |   ci_low |   ci_high |
|:--------------|:-----------|----------:|----------:|-------:|---------:|----------:|
| Mens E-Mail   | visit      |    0.0909 |    0.1397 | 0.0488 |   0.0433 |    0.0552 |
| Mens E-Mail   | conversion |    0.0046 |    0.0083 | 0.0037 |   0.0022 |    0.0053 |
| Mens E-Mail   | spend      |    0.4940 |    0.9995 | 0.5055 |   0.3054 |    0.7085 |
| Womens E-Mail | visit      |    0.0909 |    0.1363 | 0.0454 |   0.0393 |    0.0509 |
| Womens E-Mail | conversion |    0.0046 |    0.0067 | 0.0020 |   0.0006 |    0.0034 |
| Womens E-Mail | spend      |    0.4940 |    0.7178 | 0.2237 |   0.0584 |    0.4003 |

## Uplift models (Mens E-Mail, outcome = purchase, held-out half)

|                      |   qini_per_1000 |   corr_with_true_uplift |
|:---------------------|----------------:|------------------------:|
| S-learner            |           0.191 |                   0.643 |
| T-learner            |           0.169 |                   0.503 |
| Class transformation |           0.187 |                   0.063 |
| Oracle (true uplift) |           0.543 |                   1.000 |

## Decile table (S-learner)

|   decile |         n |   treated_rate |   control_rate |   mean_score |   observed_uplift |   true_uplift |
|---------:|----------:|---------------:|---------------:|-------------:|------------------:|--------------:|
|        1 | 2126.0000 |         0.0141 |         0.0085 |       0.0113 |            0.0057 |        0.0115 |
|        2 | 2125.0000 |         0.0141 |         0.0056 |       0.0066 |            0.0085 |        0.0082 |
|        3 | 2125.0000 |         0.0074 |         0.0057 |       0.0050 |            0.0017 |        0.0056 |
|        4 | 2125.0000 |         0.0095 |         0.0009 |       0.0038 |            0.0086 |        0.0040 |
|        5 | 2125.0000 |         0.0060 |         0.0062 |       0.0021 |           -0.0003 |        0.0029 |
|        6 | 2125.0000 |         0.0057 |         0.0037 |       0.0007 |            0.0020 |        0.0033 |
|        7 | 2125.0000 |         0.0029 |         0.0028 |       0.0003 |            0.0001 |        0.0025 |
|        8 | 2125.0000 |         0.0091 |         0.0029 |       0.0001 |            0.0062 |        0.0017 |
|        9 | 2125.0000 |         0.0083 |         0.0038 |       0.0000 |            0.0045 |        0.0013 |
|       10 | 2126.0000 |         0.0065 |         0.0058 |      -0.0000 |            0.0007 |        0.0012 |

## Targeting

Emailing the top 35% by predicted uplift earns $2,253 per 100k customers, against $355 for emailing everyone. Perfect knowledge of each customer's effect would earn $3,133.
12.6% of customers have a negative true effect; in the model's bottom decile that share is 40%.
