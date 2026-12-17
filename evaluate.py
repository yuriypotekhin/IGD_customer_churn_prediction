"""Common evaluator. Binary submissions supply p0, count submissions supply mu,k[,pi]."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import rankdata

from benchmark import DATA, KEY


def align(labels, predictions):
    for frame in (labels, predictions):
        if not set(KEY).issubset(frame) or frame.duplicated(KEY).any() or frame[KEY].isna().any().any():
            raise ValueError('Expected unique, nonempty customer_id,tau keys')
    if set(predictions) - set(KEY) not in ({'p0'}, {'mu', 'k'}, {'mu', 'k', 'pi'}):
        raise ValueError('Expected p0, mu/k or mu/k/pi in addition to the keys')
    merged = labels.merge(predictions, on=KEY, how='left', validate='one_to_one', indicator=True)
    if len(predictions) != len(labels) or (merged._merge != 'both').any():
        raise ValueError('Prediction keys must exactly match all snapshots of this split')
    merged = merged.drop(columns='_merge')
    for col in set(predictions) - set(KEY):
        merged[col] = pd.to_numeric(merged[col], errors='raise').astype(float)
        if not np.isfinite(merged[col]).all():
            raise ValueError(f'Non-finite {col}')
    if 'p0' in merged:
        if not merged.p0.between(0, 1).all():
            raise ValueError('p0 must be a probability')
        return merged

    n = merged.n.to_numpy()
    mu, k = merged.mu.to_numpy(), merged.k.to_numpy()
    pi = merged.pi.to_numpy() if 'pi' in merged else np.zeros(len(n))
    if (mu <= 0).any() or (k <= 0).any() or (pi < 0).any() or (pi >= 1).any():
        raise ValueError('Require mu>0, k>0, 0<=pi<1')
    # pi is the extra-zero probability, not the total probability of inactivity.
    with np.errstate(divide='ignore'):
        log_nb0 = -k * np.log1p(mu / k)
        log_p0 = np.logaddexp(np.log(pi), np.log1p(-pi) + log_nb0)
        log_nb = (gammaln(n+k) - gammaln(k) - gammaln(n+1)
                  + log_nb0 - n * np.log1p(k / mu))
    merged['p0'] = np.exp(log_p0).clip(0, 1)
    merged['nll'] = -np.where(n == 0, log_p0, np.log1p(-pi) + log_nb)
    merged['mean_n'] = (1-pi)*mu
    if not np.isfinite(merged[['p0', 'nll', 'mean_n']]).all().all():
        raise ValueError('Numerically unstable count parameters')
    return merged


def metrics(df):
    positive = df.y.to_numpy() == 1
    score = df.p0.to_numpy()
    total = positive.sum()
    if not 0 < total < len(df):
        raise ValueError('Both target classes are required')
    # Same-score examples enter the precision-recall curve at a single threshold.
    order = np.argsort(-score)
    ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
    tp = np.cumsum(positive[order])[ends]
    ap = np.dot(np.diff(np.r_[0, tp]), tp / (ends + 1)) / total
    auc = (rankdata(score)[positive].sum()-total*(total+1)/2) / (total*(len(df)-total))
    out = dict(rows=len(df), AP=ap, ROC_AUC=auc, Brier=np.mean((score-positive)**2))
    if 'nll' in df:
        out.update(NLL_count=df.nll.mean(), RMSE_count=np.sqrt(((df.mean_n-df.n)**2).mean()))
    return out


def evaluate(predictions, split='val'):
    labels = pd.read_csv(DATA / f'{split}_labels.csv')
    aligned = align(labels, predictions)
    rows = [('pooled', aligned), *aligned.groupby('tau')]
    return pd.DataFrame([{'tau': t, **metrics(frame)} for t, frame in rows])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    args = parser.parse_args()
    print(evaluate(pd.read_csv(args.file), args.split).to_string(index=False, float_format='%.6f'))
