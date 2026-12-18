import unittest
import numpy as np
import pandas as pd
from scipy.stats import nbinom

from igd_report import add_intervals, rank_info, weighted_ap, top_decile
from evaluate import metrics


class TestReport(unittest.TestCase):
    def test_grouped_resampling_and_ties(self):
        df = pd.DataFrame(dict(customer_id=[0,1,2,1,2,3],tau=[1,1,1,2,2,2],
                               y=[1,0,1,1,0,0], p0=[.7,.7,.5,.5,.3,.9]))
        info = rank_info(df.p0.to_numpy(),df.y.to_numpy(),df.customer_id.to_numpy())
        for weights in [np.ones(4,int),np.array([0,2,1,0]),np.array([1,1,0,2])]:
            selected = df.iloc[np.repeat(np.arange(len(df)),weights[df.customer_id])]
            self.assertAlmostEqual(weighted_ap(info,weights),metrics(selected)["AP"])
        kpis = top_decile(df)
        self.assertAlmostEqual(kpis["precision10"],.5)
        self.assertAlmostEqual(kpis["recall10"],1/3)

    def test_quantiles(self):
        df = pd.DataFrame(dict(mu=[2.,4.,5.],k=[2.,1.,3.],pi=[.99,.1,0.],n=[0,2,50]))
        add_intervals(df)
        self.assertEqual(list(df.covered),[True,True,False])
        self.assertEqual(df.width.iloc[0],0)
        self.assertEqual(df.width.iloc[-1],np.diff(nbinom.ppf([.05,.95],3,3/8))[0])
