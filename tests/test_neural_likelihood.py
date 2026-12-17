import unittest
import numpy as np
from scipy.stats import nbinom, poisson
try:
    import torch
    from churn_baselines.models.neural import GRUCounts
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Optional PyTorch dependency is not installed')
class LikelihoodTests(unittest.TestCase):
    def test_nb_likelihood_matches_scipy_and_finite_gradients(self):
        y = torch.tensor([0., 1., 20., 500.])
        mu = torch.tensor([.01, 2., 25., 450.], requires_grad=True)
        k = torch.tensor([.1, 1., 8., 20.], requires_grad=True)
        loss = GRUCounts(distribution='nb')._loss(y, mu, k)
        expected = -nbinom.logpmf(y.numpy(), k.detach().numpy(),
                                 k.detach().numpy()/(k.detach().numpy()+mu.detach().numpy()))
        np.testing.assert_allclose(loss.detach().numpy(), expected, atol=1e-3)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(mu.grad).all())
        self.assertTrue(torch.isfinite(k.grad).all())

    def test_poisson_likelihood_matches_scipy(self):
        y = torch.tensor([0., 1., 20., 500.])
        mu = torch.tensor([.01, 2., 25., 450.])
        loss = GRUCounts()._loss(y, mu, None)
        np.testing.assert_allclose(loss.numpy(), -poisson.logpmf(y.numpy(), mu.numpy()), atol=1e-3)
