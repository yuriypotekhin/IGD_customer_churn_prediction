import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from churn_baselines.data.prepared import load_prepared


class PreparedTests(unittest.TestCase):
    def fixture(self, root):
        for stem, tau in (("train", 100), ("val", 140), ("test", 180)):
            pd.DataFrame({"customer_id": ["a", "b"], "tau": [tau]*2, "c90": [90, 180]}).to_csv(root/f"{stem}.csv", index=False)
            pd.DataFrame({"customer_id": ["b", "a"], "tau": [tau]*2, "n": [0, 3], "y": [1, 0]}).to_csv(root/f"{stem}_labels.csv", index=False)
            np.savez(root/f"{stem}_history.npz", counts=np.array([[1]*90, [2]*90]))

    def test_merge_and_integer_tau(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            parts, context = load_prepared(root)
            np.testing.assert_array_equal(parts["train"].target, [3, 0])
            self.assertFalse(context)
            self.assertEqual(parts["train"].metadata.cutoff.iloc[0], pd.Timestamp("2000-04-10"))
            self.assertEqual((parts["test"].metadata.target_end-parts["test"].metadata.cutoff).dt.days.iloc[0], 30)

    def test_reject_misaligned_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            np.savez(root/"train_history.npz", counts=np.array([[2]*90, [1]*90]))
            with self.assertRaisesRegex(ValueError, "disagrees"):
                load_prepared(root)

    def test_reject_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            for suffix in (".csv", "_labels.csv"):
                p = root/f"val{suffix}"
                frame = pd.read_csv(p)
                frame["tau"] = 110
                frame.to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_prepared(root)
