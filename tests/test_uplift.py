import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uplift.metrics import diff_in_means, qini_coefficient, qini_curve  # noqa: E402
from uplift.models import LEARNERS, encode  # noqa: E402
from uplift.simulate import simulate  # noqa: E402


def test_simulation_schema_and_rates():
    df = simulate(n=20_000, seed=1)
    expected = {"recency", "history_segment", "history", "mens", "womens", "zip_code",
                "newbie", "channel", "segment", "visit", "conversion", "spend"}
    assert expected <= set(df.columns)
    assert df.segment.value_counts(normalize=True).between(0.30, 0.37).all()
    assert 0.002 < df.conversion.mean() < 0.02
    # Every purchase must follow a visit.
    assert (df.conversion <= df.visit).all()


def test_qini_curve_ends_at_total_incremental():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 2, 4000)
    y = rng.binomial(1, 0.1 + 0.1 * t)
    x, q = qini_curve(y, t, rng.random(4000), n_points=50)
    expected = y[t == 1].sum() - y[t == 0].sum() * t.sum() / (1 - t).sum()
    assert x[0] == 0 and q[0] == 0
    assert np.isclose(q[-1], expected)


def test_perfect_ranking_beats_random():
    rng = np.random.default_rng(1)
    n = 20_000
    responsive = rng.binomial(1, 0.3, n)
    t = rng.integers(0, 2, n)
    y = rng.binomial(1, 0.05 + 0.25 * responsive * t)
    assert qini_coefficient(y, t, responsive + rng.random(n) * 0.01) > qini_coefficient(y, t, rng.random(n)) + 5


def test_diff_in_means_ci_covers_truth():
    rng = np.random.default_rng(2)
    t = rng.integers(0, 2, 10_000)
    y = rng.normal(1.0 + 0.2 * t, 1.0)
    ate, (lo, hi) = diff_in_means(y, t, n_boot=500)
    assert lo < 0.2 < hi


def test_learners_rank_positively_against_truth():
    df = simulate(n=30_000, seed=3)
    df = df[df.segment.isin(["Mens E-Mail", "No E-Mail"])]
    t = (df.segment == "Mens E-Mail").astype(int).values
    X = encode(df)
    for name in ["S-learner", "T-learner"]:
        s = LEARNERS[name](seed=0).fit(X, t, df.conversion.values).predict_uplift(X)
        assert np.corrcoef(s, df.true_uplift_mens)[0, 1] > 0.2, name
