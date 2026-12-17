import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from .distributions import CountForecast


def features(s):
    h = s.history
    nz = h > 0
    recency = h.shape[1]-1-np.where(nz, np.arange(h.shape[1]), -1).max(axis=1)
    return np.column_stack([h[:, -w:].sum(axis=1) for w in (7, 14, 30, 60, 90)]+
                           [h.std(axis=1), nz.mean(axis=1), recency])


class BoostedCounts:
    def fit(self, s):
        self.model = HistGradientBoostingRegressor(loss="poisson", max_iter=80,
            max_leaf_nodes=7, l2_regularization=5, random_state=42).fit(features(s), s.target)
        return self

    def predict(self, s):
        return CountForecast(self.model.predict(features(s)))


class DirectChurn:
    """Specialized churn comparator; intentionally has no count distribution."""
    def fit(self, s):
        y = (s.target == 0).astype(int)
        self.constant = y.mean() if len(np.unique(y)) == 1 else None
        if self.constant is None:
            self.model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=7,
                l2_regularization=5, random_state=42).fit(features(s), y)
        return self

    def predict_zero(self, s):
        return (np.full(len(s.target), self.constant) if self.constant is not None
                else self.model.predict_proba(features(s))[:, 1])
