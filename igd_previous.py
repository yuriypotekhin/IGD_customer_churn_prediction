"""Reconstruct the colleague's published validation choices for independent inference."""
import argparse
import json
import numpy as np
import pandas as pd
from benchmark import ROOT, KEY
from igd import OUT, read_split, SEEDS
from churn_baselines.experiment import load_split
from churn_baselines.data.panel import Samples
from churn_baselines.models.neural import GRUCounts
from churn_baselines.models.statistical import Statistical
from churn_baselines.models.tabular import BoostedCounts, DirectChurn

SIMPLE = ("pooled_poisson","recent_poisson","ewma_poisson","seasonal_poisson",
          "shrinkage_nb","boosted_poisson","direct_churn")
GRUS = ("gru_poisson","gru_nb","gru_shared_nb")


def inference_inputs(split):
    x,h = read_split(split)
    h = h.astype(np.float32)
    context = np.empty_like(h)
    for tau in x.tau.unique():
        idx = x.tau.to_numpy()==tau
        context[idx] = (h[idx].sum(0,keepdims=True)-h[idx])/(idx.sum()-1)
    meta = x[KEY].rename(columns={"customer_id":"client_id"})
    meta["cutoff"] = pd.Timestamp("2000-01-01")+pd.to_timedelta(x.tau,unit="D")
    meta["target_end"] = meta.cutoff+pd.Timedelta(days=30)
    return Samples(h,context,np.full(len(x),np.nan,dtype=np.float32),meta),x[KEY].copy()


def run(seed):
    train,_,_ = load_split("train")
    prior = json.loads((ROOT/"docs/validation/metrics_all.json").read_text())
    target = {s:inference_inputs(s) for s in ("val","test")}
    out = OUT/"previous"
    out.mkdir(parents=True,exist_ok=True)
    for name in (GRUS if seed else SIMPLE):
        s = seed or 42
        print("start",name,s,flush=True)
        if name in GRUS:
            record, = [r for r in prior if r["model"]==name and int(r["seed"])==s and r["tau"]=="pooled"]
            epochs = int(float(record["selected_epoch"]))
            model = GRUCounts(shared=name=="gru_shared_nb",epochs=epochs,seed=s,
                              distribution="poisson" if name=="gru_poisson" else "nb")
            model.fit(train)
            model.save(out/f"{name}_{s}.pt")
            model = GRUCounts.load(out/f"{name}_{s}.pt")
        else:
            model = {"boosted_poisson":BoostedCounts,"direct_churn":DirectChurn}.get(
                name,lambda:Statistical(name))().fit(train)
        for split,(samples,keys) in target.items():
            frame = keys.copy()
            if name=="direct_churn":
                frame["p0"] = model.predict_zero(samples)
            else:
                forecast = model.predict(samples)
                frame["mu"] = np.maximum(forecast.mean,1e-6)
                if forecast.dispersion is not None:
                    frame["k"] = np.maximum(forecast.dispersion,1e-4)
            frame.to_csv(out/f"{name}_{s}_{split}.csv.gz",index=False,float_format="%.16g")
        print("ok",name,s,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=[0,*SEEDS])
    run(parser.parse_args().seed)
