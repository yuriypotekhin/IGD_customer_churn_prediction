import unittest
import numpy as np
import pandas as pd
try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("Optional PyTorch dependency is not installed") from error

from igd import loss_per_row, predict
from igd_extended import Extended, LongHistory, design_long, seasonal
from evaluate import align


class TestExtended(unittest.TestCase):
    def test_calendar(self):
        for size in (97,367):
            np.testing.assert_allclose(seasonal(np.ones((3,size))),1.)

    def test_exposure_and_future(self):
        events = LongHistory.__new__(LongHistory)
        events.key = np.r_[1000+np.arange(100),2000+np.arange(50,101)]
        frame = pd.DataFrame(dict(customer_id=[1,2],tau=97,recency=1,c90=[90,47]))
        aux = design_long(events,frame,1.,True)
        np.testing.assert_allclose(aux[:,:4].numpy(),0.,atol=1e-6)
        original = design_long(events,frame,1.)
        events.key = events.key[events.key%1000 < 97]
        torch.testing.assert_close(original,design_long(events,frame,1.))
        for mode in ("D7","D7off","D7flat","D7bce"):
            model = Extended(mode)
            z = torch.randn(2,16)
            out = model(z,aux)
            n = torch.tensor([0.,6.])
            loss = loss_per_row(out,n)
            (loss.mean()+model.penalty(out,aux)).backward()
            pred = predict(model,(z,aux),frame)
            if mode != "D7bce":
                truth = frame[["customer_id","tau"]].assign(n=[0,6],y=[1,0])
                np.testing.assert_allclose(loss.detach().numpy(),align(truth,pred).nll,rtol=1e-5)
                np.testing.assert_allclose(pred.mu,30.,rtol=1e-6)
