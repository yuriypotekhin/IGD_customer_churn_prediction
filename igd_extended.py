"""IGD with all observed days, a frozen transaction encoder, and matched ablations."""
import argparse
import time
import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import inputs
from igd import OUT, fit
from igd_events import Events
from igd_ht import frozen_features

EXTENDED = ("D7", "D7flat", "D7off", "D7bce", "D7c")
PENALTY = .001


class LongHistory(Events):
    def bounds(self, frame, limit=256):
        start = frame.customer_id.to_numpy(np.int64)*1000
        hi = np.searchsorted(self.key, start+frame.tau.to_numpy())
        lo = np.maximum(np.searchsorted(self.key, start), hi-limit)
        assert np.all(hi > lo)
        return lo, hi

    def daily(self, day):
        # The client's first observed purchase serves as the start of observation.
        days = self.key % 1000
        past = days < day
        ids, idx = np.unique(self.key[past]//1000, return_inverse=True)
        counts = np.zeros((len(ids),day), np.int32)
        np.add.at(counts, (idx, days[past]), 1)
        return ids, counts


def seasonal(counts):
    day = counts.shape[1]
    y = counts.sum(0).astype(float)
    start = np.argmax(counts > 0, axis=1)
    observed = np.cumsum(np.bincount(start,minlength=day))
    d = np.arange(day+30)
    terms = [np.ones_like(d), d/day]
    periods = [7.,30.4] + ([365.] if day >= 365 else [])
    for period in periods:
        terms.extend((np.sin(2*np.pi*d/period),np.cos(2*np.pi*d/period)))
    x = np.stack(terms,axis=1)
    exposure = observed * y.sum()/observed.sum()

    def objective(b):
        eta = x[:day] @ b
        mean = exposure * np.exp(eta)
        return (mean-y*eta).sum()/y.sum(), x[:day].T @ (mean-y)/y.sum()

    res = minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True)
    if not res.success:
        raise RuntimeError(res.message)
    g = np.exp(x @ res.x)
    return g / g[:day].mean()


def design_long(events, frame, rate, flat=False):
    aux = np.empty((len(frame),6))
    for day in np.unique(frame.tau):
        mask = frame.tau.to_numpy()==day
        ids, counts = events.daily(day)
        g = np.ones(day+30) if flat else seasonal(counts)
        clients = frame.customer_id.to_numpy()[mask]
        rows = np.searchsorted(ids,clients)
        np.testing.assert_array_equal(ids[rows],clients)
        h = counts[rows]
        np.testing.assert_array_equal(h[:,-90:].sum(1),frame.c90.to_numpy()[mask])
        first = np.argmax(h>0,axis=1)
        decay = np.exp(-np.arange(day,0,-1)[:,None]/np.array([7.,30.,90.,365.]))
        denom = np.cumsum((decay*g[:day,None])[::-1],axis=0)[::-1][first]
        aux[mask,:4] = np.log((rate+h@decay)/(1.+denom))
        aux[mask,4] = np.log1p(frame.recency.to_numpy()[mask])
        aux[mask,5] = np.log(g[day:].sum())
    return torch.tensor(aux,dtype=torch.float32)


class Extended(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
        self.head = nn.Sequential(nn.Linear(21,32),nn.Tanh(),
                                  nn.Linear(32,1 if mode=="D7bce" else 7))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].bias[0 if mode=="D7bce" else 2] = -2.

    def forward(self,z,aux):
        if self.mode == "D7off":
            z = torch.zeros_like(z)
        out = self.head(torch.cat((z,aux[:,:5]),dim=1))
        if self.mode == "D7bce":
            return out
        delta = out[:,0].clamp(-8,8)
        mix = out[:,3:].softmax(dim=1)
        log_mu = (mix*aux[:,:4]).sum(1)+delta+aux[:,5]
        return torch.stack((log_mu,F.softplus(out[:,1])+.001,out[:,2],delta),dim=1)

    def penalty(self,out,aux):
        return PENALTY*out[:,3].square().mean() if out.shape[1]>1 else 0.


def run(seed, plain=False):
    torch.set_num_threads(1)
    events = LongHistory()
    frames = [inputs(s) for s in ("train","val")]
    rate = float(frames[0].c90.mean()/90)
    kind = "D6c" if plain else "D6"
    z = [frozen_features(events,kind,seed,frame) for frame in frames]
    features = {flat:[(v,design_long(events,f,rate,flat)) for v,f in zip(z,frames)]
                for flat in ((False,) if plain else (False,True))}
    for mode in EXTENDED:
        if (mode == "D7c") != plain:
            continue
        start = time.monotonic()
        torch.manual_seed(seed)
        fit(Extended(mode),f"{mode}_{seed}",seed,20,OUT,rate,
            *features[mode=="D7flat"],*frames,start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("--plain",action="store_true")
    args = parser.parse_args()
    run(args.seed,args.plain)
