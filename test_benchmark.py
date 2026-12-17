import unittest

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from scipy.stats import nbinom

from baseline import gradient
from benchmark import CUTS, DATA, EXPECTED, KEY, inputs, snapshot
from evaluate import align, metrics


class BenchmarkTests(unittest.TestCase):
    def test_windows(self):
        counts = np.zeros((3, 131), dtype=int)
        counts[0, [10, 100, 130]] = 1
        counts[1, [9, 100]] = 1
        counts[2, 99] = 2
        ids = np.array([4, 5, 6])
        x, y, history = snapshot(ids, counts, 100)
        self.assertEqual(list(x.customer_id), [4, 6])
        self.assertEqual(list(x.recency), [90, 1])
        self.assertEqual(list(y.n), [1, 0])
        self.assertEqual(list(y.y), [0, 1])
        counts[:, 100:] = 0
        new_x, _, new_history = snapshot(ids, counts, 100)
        pd.testing.assert_frame_equal(x, new_x)
        np.testing.assert_array_equal(history, new_history)
        with self.assertRaises(ValueError):
            snapshot(ids, counts, 102)

    def setUp(self):
        self.labels = pd.DataFrame({'customer_id': [3, 4], 'tau': [97, 97], 'n': [0, 2], 'y': [1, 0]})
        self.pred = self.labels[KEY].assign(p0=[.9, .1])

    def test_scores_and_ties(self):
        perfect = metrics(align(self.labels, self.pred.iloc[::-1]))
        self.assertEqual(perfect['AP'], 1)
        self.assertEqual(perfect['ROC_AUC'], 1)
        self.assertAlmostEqual(perfect['Brier'], .01)
        tied = metrics(align(self.labels, self.pred.assign(p0=.2)))
        self.assertEqual(tied['AP'], .5)
        self.assertEqual(tied['ROC_AUC'], .5)

    def test_invalid_predictions(self):
        for bad in (self.pred.iloc[:1], self.pred.assign(customer_id=3),
                    self.pred.assign(tau=1), self.pred.assign(p0=np.nan),
                    self.pred.assign(p0=2), self.pred.assign(y=1),
                    self.pred[KEY].assign(mu=1, k=0)):
            with self.assertRaises(ValueError):
                align(self.labels, bad)

    def test_count_likelihood(self):
        for pi in [0., .25]:
            pred = self.labels[KEY].assign(mu=4., k=2.)
            if pi:
                pred['pi'] = pi
            result = align(self.labels, pred)
            pmf = nbinom.pmf([0, 2], 2, 2/6) * (1-pi)
            pmf[0] += pi
            np.testing.assert_allclose(result.p0, pmf[0])
            np.testing.assert_allclose(result.nll, -np.log(pmf))
            np.testing.assert_allclose(result.mean_n, 4*(1-pi))

    def test_zinb_training_gradient(self):
        n = self.labels.n.to_numpy()
        def objective(w):
            a, b, c = w.reshape(2, 3).T
            frame = self.labels[KEY].assign(mu=np.exp(a), k=np.exp(b), pi=1/(1+np.exp(-c)))
            return align(self.labels, frame).nll.sum()
        def grad(w):
            return gradient('zinb', w.reshape(2, 3), n, 0.).ravel()
        self.assertLess(check_grad(objective, grad, np.arange(6)/3, epsilon=1e-6), 1e-4)

    @unittest.skipUnless((DATA / 'train.csv').exists(), 'Run benchmark.py for the full check')
    def test_exported_data(self):
        for split, dates in CUTS.items():
            x = inputs(split)
            labels = pd.read_csv(DATA / f'{split}_labels.csv')
            self.assertEqual((len(x), labels.y.sum()), EXPECTED[split])
            self.assertEqual(tuple(x.tau.unique()), dates)
            pd.testing.assert_frame_equal(x[KEY], labels[KEY])
            np.testing.assert_array_equal(labels.y, labels.n == 0)
            with np.load(DATA / f'{split}_history.npz') as data:
                history = data['counts']
                self.assertEqual(history.shape, (len(x), 90))
                for key in KEY:
                    np.testing.assert_array_equal(data[key], x[key])
                for days in (7, 30, 60, 90):
                    np.testing.assert_array_equal(history[:, -days:].sum(1), x[f'c{days}'])


if __name__ == '__main__':
    unittest.main()
