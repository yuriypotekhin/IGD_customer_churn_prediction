"""Increasing complexity: pooled -> personal -> decay -> seasonality -> shrinkage NB."""
import numpy as np
from .distributions import CountForecast


class Statistical:
    def __init__(self, kind, horizon=30):
        self.kind, self.horizon = kind, horizon

    def fit(self, samples):
        self.pooled_rate = samples.history.mean()
        self.dispersion = None
        if self.kind == "shrinkage_nb":
            mu = self._mean(samples.history)
            alpha = np.maximum(np.sum((samples.target-mu)**2-mu)/max(np.sum(mu**2), 1e-6), 1e-6)
            self.dispersion = 1/alpha
        return self

    def _mean(self, h):
        if self.kind == "pooled_poisson":
            return np.full(len(h), self.horizon*self.pooled_rate)
        if self.kind == "recent_poisson":
            return h[:, -30:].mean(axis=1)*self.horizon
        if self.kind == "ewma_poisson":
            weights = .5**(np.arange(h.shape[1]-1, -1, -1)/14)
            return h @ weights/weights.sum()*self.horizon
        if self.kind == "seasonal_poisson":
            return sum(h[:, offset::7].mean(axis=1) for offset in
                       ((h.shape[1]+np.arange(self.horizon)) % 7))
        if self.kind == "shrinkage_nb":
            # 14 pseudo-days at population rate stabilize sparse histories.
            return (h.sum(axis=1)+14*self.pooled_rate)/(h.shape[1]+14)*self.horizon
        raise ValueError(self.kind)

    def predict(self, samples):
        return CountForecast(np.maximum(self._mean(samples.history), 1e-6), self.dispersion)
