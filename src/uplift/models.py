"""Three standard uplift learners behind one interface."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURES = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]
CATEGORICAL = ["zip_code", "channel"]


def encode(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    X["log_history"] = np.log(X.pop("history"))
    return pd.get_dummies(X, columns=CATEGORICAL, drop_first=False, dtype=float)


def _gbm(seed):
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=200,
        l2_regularization=1.0, random_state=seed,
    )


class SLearner:
    """One model with the treatment flag as a feature."""

    def __init__(self, seed: int = 0):
        self.model = _gbm(seed)

    def fit(self, X, t, y):
        self.model.fit(X.assign(_t=t), y)
        return self

    def predict_uplift(self, X):
        p1 = self.model.predict_proba(X.assign(_t=1))[:, 1]
        p0 = self.model.predict_proba(X.assign(_t=0))[:, 1]
        return p1 - p0


class TLearner:
    """Separate response models for treated and control customers."""

    def __init__(self, seed: int = 0):
        self.m1, self.m0 = _gbm(seed), _gbm(seed + 1)

    def fit(self, X, t, y):
        t = np.asarray(t)
        self.m1.fit(X[t == 1], y[t == 1])
        self.m0.fit(X[t == 0], y[t == 0])
        return self

    def predict_uplift(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class ClassTransformation:
    """Jaskowski & Jaroszewicz (2012) label transformation.

    With a 50/50 split, Z = Y*T + (1-Y)*(1-T) and uplift = 2*P(Z=1) - 1.
    Re-weighting handles unequal arm sizes.
    """

    def __init__(self, seed: int = 0):
        self.model = _gbm(seed)

    def fit(self, X, t, y):
        t, y = np.asarray(t), np.asarray(y)
        p = t.mean()
        z = (y * t + (1 - y) * (1 - t)).astype(int)
        w = np.where(t == 1, 0.5 / p, 0.5 / (1 - p))
        self.model.fit(X, z, sample_weight=w)
        return self

    def predict_uplift(self, X):
        return 2 * self.model.predict_proba(X)[:, 1] - 1


LEARNERS = {"S-learner": SLearner, "T-learner": TLearner, "Class transformation": ClassTransformation}
