"""CPU reference models. No validation or test labels needed for inference."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit

from benchmark import FEATURES, KEY, ROOT, inputs, training_set


def logistic(x, y, target):
    def loss(w):
        s = x @ w
        nll = np.logaddexp(0, s).sum() - y @ s + .5 * (w[1:] @ w[1:])
        grad = x.T @ (expit(s)-y) + np.r_[0, w[1:]]
        return nll, grad
    fit = minimize(loss, np.zeros(x.shape[1]), method='L-BFGS-B', jac=True)
    if not fit.success:
        raise RuntimeError(fit.message)
    return expit(target @ fit.x)


def gradient(mode, out, n, offset):
    """Gradient of per-observation NLL with respect to the output logits."""
    z = (n == 0)
    if mode == 'bce':
        return expit(out) - z[:, None]
    mu = np.exp(offset + out[:, 0])
    k = np.exp(out[:, 1])
    logp = -np.log1p(mu/k)
    dmu = k*(n-mu)/(k+mu)
    dk = k*(digamma(n+k)-digamma(k)+logp+(mu-n)/(k+mu))
    if mode == 'nb':
        return -np.column_stack([dmu, dk])
    a = out[:, 2]
    # Conditional probability of an extra zero given the observation.
    r = np.where(z, expit(a - k*logp), 0.)
    return np.column_stack([-(1-r)*dmu, -(1-r)*dk, expit(a)-r])


def mlp(mode, seed, x, n, offset, target):
    """One tanh layer, trained with Adam on log-transformed features."""
    loc, scale = x.mean(0), x.std(0)
    x = np.column_stack([(x-loc)/scale, np.ones(len(x))])
    target = np.column_stack([(target-loc)/scale, np.ones(len(target))])
    rng = np.random.default_rng(seed)
    w = rng.normal(0, .3, (x.shape[1], 32))
    v = rng.normal(0, .02, (33, 3))
    v[-1, :] = [0., 1., -2.]
    if mode == 'bce':
        v = v[:, 2:].copy()
    if mode == 'nb':
        v = v[:, :2].copy()
    m = [np.zeros_like(p) for p in (w, v)]
    s = [np.zeros_like(p) for p in (w, v)]
    step = 0

    def hidden(batch):
        return np.column_stack([np.tanh(batch @ w), np.ones(len(batch))])

    for epoch in range(20):
        order = rng.permutation(len(n))
        for lo in range(0, len(n), 512):
            idx = order[lo:lo+512]
            h = hidden(x[idx])
            grad = gradient(mode, h @ v, n[idx], offset[idx]) / len(idx)
            dw = x[idx].T @ ((grad @ v[:-1].T) * (1.-h[:, :-1]**2))
            dv = h.T @ grad
            step += 1
            for j, (param, g) in enumerate([(w, dw), (v, dv)]):
                m[j] = .9*m[j] + .1*g
                s[j] = .999*s[j] + .001*g*g
                param -= .003 * (m[j]/(1.-.9**step)) / (np.sqrt(s[j]/(1.-.999**step)) + 1e-8)
    return hidden(target) @ v


def predict(mode, split, seed):
    train, target = training_set(), inputs(split)
    pred = target[KEY].copy()
    x, xt = [np.log1p(f[FEATURES].to_numpy()) for f in (train, target)]
    if mode == 'constant':
        pred['p0'] = train.y.mean()
    elif mode == 'logistic':
        pred['p0'] = logistic(np.column_stack([np.ones(len(x)), x]), train.y.to_numpy(),
                              np.column_stack([np.ones(len(xt)), xt]))
    else:
        out = mlp(mode, seed, x, train.n.to_numpy(), np.log(train.c90.to_numpy()/3.), xt)
        if mode == 'bce':
            pred['p0'] = expit(out[:, 0])
        else:
            pred['mu'] = np.exp(np.log(target.c90.to_numpy()/3.) + out[:, 0])
            pred['k'] = np.exp(out[:, 1])
            if mode == 'zinb':
                pred['pi'] = expit(out[:, 2])
    return pred


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['constant', 'logistic', 'bce', 'nb', 'zinb'], default='logistic')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    path = args.output or ROOT / 'predictions' / f'{args.model}_{args.split}_{args.seed}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    predict(args.model, args.split, args.seed).to_csv(path, index=False)
    print(path)
