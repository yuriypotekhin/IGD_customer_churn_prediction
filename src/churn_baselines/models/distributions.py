from dataclasses import dataclass
import numpy as np
from scipy.stats import poisson, nbinom


@dataclass
class CountForecast:
    mean: np.ndarray
    dispersion: float | np.ndarray | None = None

    def distribution(self):
        mu = np.maximum(np.asarray(self.mean), 1e-6)
        if self.dispersion is None:
            return poisson(mu)
        r = np.maximum(self.dispersion, 1e-4)
        return nbinom(r, r/(r+mu))

    def zero_probability(self):
        return self.distribution().pmf(0)

    def logpmf(self, y):
        return self.distribution().logpmf(y)

    def interval(self, coverage=.9):
        return self.distribution().ppf((1-coverage)/2), self.distribution().ppf((1+coverage)/2)
