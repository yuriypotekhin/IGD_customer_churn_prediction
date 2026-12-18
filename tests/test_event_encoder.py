import unittest
import numpy as np
try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("Optional PyTorch dependency is not installed") from error

from igd_ht import EventTransformer, allowed_mask


class TestEventEncoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_mask(self):
        m = allowed_mask(5,[1,3],np.random.default_rng(42))
        self.assertTrue(m[5,:2].all())
        self.assertFalse(m[5,2:5].any())
        self.assertFalse(m[5,6])
        self.assertTrue(m[2,5])
        self.assertFalse(m[2,:2].any())
        self.assertFalse(m[2,3:5].any())
        self.assertEqual(int(m[4,5:].sum()),1)

    def test_future_and_padding(self):
        net = EventTransformer(15).eval()
        mcc = torch.randint(0,15,(2,14))
        attr = torch.randn(2,14,3)
        lengths = torch.tensor([6,14])
        for kind in ("D6","D6c"):
            full = net(mcc,attr,lengths,kind,extract=True)
            small = net(mcc[:1,:6],attr[:1,:6],lengths[:1],kind,extract=True)
            torch.testing.assert_close(full[0],small[0],atol=2e-6,rtol=1e-5)
            for seed in range(3):
                x = net(mcc,attr,lengths,kind,np.random.default_rng(seed))
                y = attr.clone()
                y[:,6:] += 123
                z = net(mcc,y,lengths,kind,np.random.default_rng(seed))
                torch.testing.assert_close(x[:,:6],z[:,:6])
