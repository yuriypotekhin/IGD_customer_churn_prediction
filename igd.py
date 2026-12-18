"""Controlled CPU experiments for IGD on the Gender v1 benchmark."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize

from benchmark import DATA, KEY, ROOT, CUTS, EXPECTED
from evaluate import align, metrics

OUT = ROOT / "results" / "igd"
# C1/C2/D1 share a personal GRU and log(c90/3).
# D2-D5 share an augmented head. D4s is the extra seasonal ablation.
MODES = ("C1", "C2", "D1", "D2", "D3", "D4", "D5", "D4s")
SEEDS = (42, 43, 44)
FROZEN = ("D6", "D6c")


def background(y, seasonal=False):
    """Fit a Poisson trend on past daily cohort totals and extrapolate 30 days."""
    if len(y) != 90 or np.mean(y) <= 0:
        raise ValueError("Expected 90 observed cohort totals with nonzero mean")
    days = np.arange(-90, 30)
    features = [np.ones(120), days/90.]
    if seasonal:
        for period in (7., 30.4):
            features.extend([np.sin(2*np.pi*days/period), np.cos(2*np.pi*days/period)])
    x = np.column_stack(features)
    target = y/np.mean(y)

    def loss(b):
        z = x[:90] @ b
        return (np.exp(z)-target*z).sum(), x[:90].T @ (np.exp(z)-target)

    fit = minimize(loss, np.zeros(len(features)), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    g = np.exp(x @ fit.x)
    return g / g[:90].mean()


def design(history, dates, rate, mode):
    """Features use only the last 90 days of each eligible client at the cutoff."""
    ages = np.arange(90, 0, -1)
    weights = np.exp(-ages[:, None] / np.array([7., 30., 90.]))
    rate_num = history @ weights + rate  # one pseudo-day at the train mean rate
    rate_den = np.empty_like(rate_num)
    exposure = np.empty(len(history))
    for day in np.unique(dates):
        mask = dates == day
        g = np.ones(120)
        if mode in ("D4", "D5", "D4s", *FROZEN):
            g = background(history[mask].sum(0, dtype=np.float64), mode == "D4s")
        rate_den[mask] = 1. + g[:90] @ weights
        exposure[mask] = g[90:].sum()
    c90 = history.sum(1)
    if np.any(c90 <= 0):
        raise ValueError("No purchases in past window")
    gap = 1 + np.argmax(history[:, ::-1] > 0, axis=1)
    # Columns: log baseline, three log personal rates, log gap, log G.
    aux = np.column_stack([np.log(c90/3.), np.log(rate_num/rate_den),
                           np.log1p(gap), np.log(exposure)])
    x = torch.from_numpy(np.log1p(history.astype("float32"))[:, :, None])
    return x, torch.tensor(aux, dtype=torch.float32)


def read_split(split):
    x = pd.read_csv(DATA/f"{split}.csv")
    with np.load(DATA/f"{split}_history.npz") as batch:
        for key in KEY:
            np.testing.assert_array_equal(batch[key], x[key].to_numpy())
        history = batch["counts"]
    assert tuple(x.tau.unique()) == CUTS[split] and len(x) == EXPECTED[split][0]
    assert history.shape == (len(x), 90) and not x.duplicated(KEY).any()
    np.testing.assert_array_equal(history.sum(1), x.c90)
    return x, history


def labels_for(split, x):
    y = pd.read_csv(DATA/f"{split}_labels.csv")
    pd.testing.assert_frame_equal(x[KEY], y[KEY])
    np.testing.assert_array_equal(y.y, y.n == 0)
    return y


class IGD(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.gru = nn.GRU(1, 16, batch_first=True) if mode not in ("D5", *FROZEN) else None
        self.simple = mode in ("C1", "C2", "D1")
        if self.simple:
            self.head = nn.Linear(17, {"C1": 1, "C2": 2, "D1": 3}[mode])
            last = self.head
        else:
            self.head = nn.Sequential(nn.Linear(21, 32), nn.Tanh(), nn.Linear(32, 6))
            last = self.head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            if mode == "C1":
                last.bias[0] = -2.
            elif mode != "C2":
                last.bias[2] = -2.

    def forward(self, x, aux):
        if self.mode in FROZEN:
            z = x
        else:
            z = self.gru(x)[1][-1] if self.gru is not None else aux.new_zeros((len(aux), 16))
        out = self.head(torch.cat([z, aux[:, :1 if self.simple else 5]], dim=1))
        if self.mode == "C1":
            return out
        base = aux[:, 0]
        if self.mode in ("D3", "D4", "D5", "D4s", *FROZEN):
            mix = F.softmax(out[:, 3:6], dim=1)
            base = (mix * aux[:, 1:4]).sum(1) + aux[:, 5]
        log_mu = base + out[:, 0].clamp(-8, 8)
        k = F.softplus(out[:, 1]) + .001
        return torch.cat([log_mu[:, None], k[:, None], out[:, 2:3]], dim=1)


def loss_per_row(output, n):
    if output.shape[1] == 1:
        return F.binary_cross_entropy_with_logits(output[:, 0], (n == 0).float(), reduction="none")
    log_mu, k = output[:, 0], output[:, 1]
    log_ratio = log_mu - k.log()
    log_nb0 = -k * F.softplus(log_ratio)
    log_nb = (torch.lgamma(n+k) - torch.lgamma(k) - torch.lgamma(n+1)
              + log_nb0 - n*F.softplus(-log_ratio))
    if output.shape[1] == 2:
        return -log_nb
    a = output[:, 2]
    log_active = F.logsigmoid(-a)
    log_zero = torch.logaddexp(F.logsigmoid(a), log_active+log_nb0)
    return -torch.where(n == 0, log_zero, log_active+log_nb)


@torch.no_grad()
def predict(net, features, frame):
    net.eval()
    x, aux = features
    out = torch.cat([net(x[i:i+1024], aux[i:i+1024]) for i in range(0, len(x), 1024)]).double()
    pred = frame[KEY].copy()
    if out.shape[1] == 1:
        pred["p0"] = out[:, 0].sigmoid().numpy()
    else:
        pred["mu"] = out[:, 0].exp().numpy()
        pred["k"] = out[:, 1].numpy()
        if out.shape[1] >= 3:
            pred["pi"] = out[:, 2].sigmoid().numpy()
    return pred


def train(mode, seed, epochs, output, embeddings=None):
    start = time.monotonic()
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    name = f"{mode}_{seed}"
    train_x, history = read_split("train")
    val_x, val_h = read_split("val")
    rate = float(history.mean())
    x, aux = design(history, train_x.tau.to_numpy(), rate, mode)
    valid = design(val_h, val_x.tau.to_numpy(), rate, mode)
    if mode in FROZEN:
        x = embeddings["train"]
        valid = embeddings["val"], valid[1]
    return fit(IGD(mode), name, seed, epochs, output, rate, (x, aux), valid, train_x, val_x, start)


def fit(net, name, seed, epochs, output, rate, features, valid, train_x, val_x, start):
    mode = net.mode
    x, aux = features
    n = torch.tensor(labels_for("train", train_x).n.to_numpy(), dtype=torch.float32)
    yval = labels_for("val", val_x)
    opt = torch.optim.Adam(net.parameters(), lr=.003, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    best, records = {}, []
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs+1):
        net.train()
        total = 0.
        for idx in torch.randperm(len(n), generator=gen).split(512):
            opt.zero_grad(set_to_none=True)
            out = net(x[idx], aux[idx])
            loss = loss_per_row(out, n[idx]).mean()
            if hasattr(net, "penalty"):
                loss = loss + net.penalty(out, aux[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(idx)
        pred = predict(net, valid, val_x)
        scores = metrics(align(yval, pred))
        record = dict(epoch=epoch, train_loss=total/len(n), **scores, seconds=time.monotonic()-start)
        print(name, json.dumps(record), flush=True)
        records.append(record)
        for criterion in ("AP", "NLL_count"):
            if criterion not in scores:
                continue
            value = scores[criterion] * (-1 if criterion == "AP" else 1)
            if criterion not in best or value < best[criterion][0]:
                best[criterion] = (value, epoch, copy.deepcopy(net.state_dict()))
    for criterion, (_, epoch, weights) in best.items():
        stem = f"{name}_{criterion}"
        torch.save(dict(mode=mode, seed=seed, epoch=epoch, criterion=criterion, rate=rate,
                        weights=weights), output/f"{stem}.pt")
        net.load_state_dict(weights)
        pred = predict(net, valid, val_x)
        assert np.isclose(metrics(align(yval, pred))[criterion], records[epoch-1][criterion])
        pred.to_csv(output/f"{stem}_val.csv.gz", index=False, float_format="%.16g")
    pd.DataFrame(records).to_csv(output/f"{name}_history.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("seed", type=int)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    train(args.mode, args.seed, args.epochs, args.out)
