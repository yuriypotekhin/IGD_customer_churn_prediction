import unittest
import numpy as np
import pandas as pd
try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("Optional PyTorch dependency is not installed") from error

from evaluate import align
from igd import IGD, MODES, background, design, loss_per_row


class TestIGD(unittest.TestCase):
    def test_loss(self):
        y = torch.tensor([0., 1., 15., 267.], dtype=torch.float64)
        labels = pd.DataFrame(dict(n=y.numpy(), y=(y == 0).numpy(),
                                   customer_id=np.arange(len(y)), tau=97))
        pred = labels[["customer_id", "tau"]].assign(mu=[.02, 10., 50., 200.], k=[.1, 1., 8., 500.])
        for extra in [False, True]:
            columns = [np.log(pred.mu), pred.k]
            if extra:
                pred = pred.assign(pi=[.2,.9,.01,.3])
                columns.append(np.log(pred.pi/(1-pred.pi)))
            out = torch.tensor(np.column_stack(columns), requires_grad=True)
            loss = loss_per_row(out, y)
            np.testing.assert_allclose(loss.detach().numpy(), align(labels,pred).nll, atol=1e-10)
            loss.sum().backward()
            self.assertTrue(torch.isfinite(out.grad).all())
        nb = torch.tensor([[.3,1.],[-1.,2.]])
        zinb = torch.cat([nb, torch.full((2,1), -50.)], 1)
        torch.testing.assert_close(loss_per_row(nb,y[:2]),loss_per_row(zinb,y[:2]))

    def test_causal_background(self):
        for seasonal in [False, True]:
            np.testing.assert_allclose(background(np.full(90, 8.), seasonal), 1.)
        history = np.ones((4,90))
        dates = np.array([97,97,127,127])
        _, aux = design(history, dates, 1., "D4")
        np.testing.assert_allclose(aux[:, 1:4].numpy(), 0., atol=1e-12)
        np.testing.assert_allclose(aux[:, 5].exp().numpy(), 30., rtol=1e-6)
        history[2:, 70:] *= 2
        _, changed = design(history, dates, 1., "D4")
        torch.testing.assert_close(aux[:2], changed[:2])
        self.assertGreater(float(changed[3,5]),float(aux[3,5]))

    def test_initialization_and_gradients(self):
        torch.set_num_threads(1)
        n = torch.tensor([0., 10., 267.])
        for mode in MODES:
            net = IGD(mode)
            x, aux = design(np.ones((3,90)),np.full(3,97),1.,mode)
            out = net(x, aux)
            if mode != "C1":
                torch.testing.assert_close(out[:,0].exp(),torch.full_like(n,30.))
            loss_per_row(out,n).mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
