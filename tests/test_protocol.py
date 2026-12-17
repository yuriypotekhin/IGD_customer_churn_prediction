import unittest
import numpy as np
import pandas as pd
from churn_baselines.data.panel import make_samples, temporal_split
from churn_baselines.data.synthetic import generate
from churn_baselines.models.statistical import Statistical


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = generate(clients=12)
        cls.s = make_samples(cls.p, "2020-01-01", "2021-12-21")

    def test_future_cannot_change_past_features(self):
        cutoff = self.s.metadata.cutoff.iloc[2]
        extra = pd.DataFrame({"client_id": ["0"]*100, "timestamp": [cutoff]*100})
        changed = make_samples(pd.concat([self.p, extra]), "2020-01-01", "2021-12-21")
        a = self.s.subset(self.s.metadata.cutoff == cutoff)
        b = changed.subset(changed.metadata.cutoff == cutoff)
        np.testing.assert_array_equal(a.history, b.history)
        np.testing.assert_array_equal(a.context, b.context)
        self.assertEqual(b.target.sum()-a.target.sum(), 100)

    def test_purged_boundaries(self):
        parts = temporal_split(self.s, "2021-06-01", "2021-09-01")
        self.assertLessEqual(parts["train"].metadata.target_end.max(), parts["validation"].metadata.cutoff.min())
        self.assertLessEqual(parts["validation"].metadata.target_end.max(), parts["test"].metadata.cutoff.min())

    def test_distribution_and_seasonality(self):
        for name in ("pooled_poisson", "recent_poisson", "ewma_poisson", "seasonal_poisson", "shrinkage_nb"):
            model = Statistical(name).fit(self.s)
            f = model.predict(self.s)
            self.assertTrue(np.isfinite(f.logpmf(self.s.target)).all())
            self.assertTrue(((f.zero_probability() >= 0) & (f.zero_probability() <= 1)).all())
        np.testing.assert_allclose(Statistical("seasonal_poisson").fit(self.s)._mean(np.ones((3, 90))), 30)

    def test_context_does_not_use_heldout_clients(self):
        excluded = ["0"]
        a = make_samples(self.p, "2020-01-01", "2021-12-21", excluded_context_clients=excluded)
        modified = self.p.copy()
        modified = pd.concat([modified, self.p[self.p.client_id == "0"]], ignore_index=True)
        b = make_samples(modified, "2020-01-01", "2021-12-21", excluded_context_clients=excluded)
        np.testing.assert_allclose(a.context, b.context)


if __name__ == "__main__":
    unittest.main()
