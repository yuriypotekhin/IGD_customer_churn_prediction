"""Reproducible Gender v1 validation experiment; never reads/evaluates test targets."""
import argparse
import json
import sys
import time
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.stats import nbinom
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from .data.panel import Samples
from .models.statistical import Statistical
from .models.tabular import BoostedCounts, DirectChurn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_split(split):
    root = ROOT/'data'/'v1'
    x = pd.read_csv(root/f'{split}.csv', dtype={'customer_id': str})
    labels = pd.read_csv(root/f'{split}_labels.csv', dtype={'customer_id': str})
    labels = x[['customer_id', 'tau']].merge(labels, on=['customer_id', 'tau'], validate='one_to_one')
    with np.load(root/f'{split}_history.npz') as z:
        h = z['counts'].astype(np.float32)
        np.testing.assert_array_equal(z['customer_id'].astype(str), x.customer_id)
        np.testing.assert_array_equal(z['tau'], x.tau)
    np.testing.assert_array_equal(h.sum(axis=1), x.c90)
    # Gender v1 snapshots include ALL eligible customers, verified against benchmark.py.
    # Build contemporaneous leave-self-out average, exclusively from histories < tau.
    context = np.empty_like(h)
    for tau in x.tau.unique():
        ids = np.flatnonzero(x.tau.to_numpy() == tau)
        context[ids] = (h[ids].sum(axis=0, keepdims=True)-h[ids])/(len(ids)-1)
    meta = x[['customer_id', 'tau']].rename(columns={'customer_id': 'client_id'})
    meta['cutoff'] = pd.Timestamp('2000-01-01')+pd.to_timedelta(meta.tau, unit='D')
    meta['target_end'] = meta.cutoff+pd.Timedelta(days=30)
    return Samples(h, context, labels.n.to_numpy(dtype=np.float32), meta), x, labels


def score(frame):
    positive = frame.actual == 0
    out = dict(AP=average_precision_score(positive, frame.p_zero),
               ROC_AUC=roc_auc_score(positive, frame.p_zero),
               Brier=brier_score_loss(positive, frame.p_zero), samples=len(frame),
               zero_share=float(positive.mean()))
    if 'nll' in frame:
        out.update(NLL_count=frame.nll.mean(), MAE_count=np.abs(frame.actual-frame['mean']).mean(),
                   RMSE_count=np.sqrt(np.mean((frame.actual-frame['mean'])**2)))
    if 'lower_90' in frame:
        out['coverage_90'] = np.mean((frame.actual >= frame.lower_90) & (frame.actual <= frame.upper_90))
        out['width_90'] = np.mean(frame.upper_90-frame.lower_90)
    return out


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--stage', choices=['baselines', 'neural'], required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--output', default='results/gender_v1')
    args = p.parse_args()
    out = ROOT/args.output
    for directory in ['predictions','models','training','metrics']:
        (out/directory).mkdir(parents=True, exist_ok=True)
    train, _, _ = load_split('train')
    valid, vx, vy = load_split('val')
    if train.metadata.target_end.max() > valid.metadata.cutoff.min():
        raise ValueError('Overlapping labels')
    def save(name, seed, started, forecast=None, binary=None, frame=None, selected_epoch=None):
        if frame is None:
            frame = vx[['customer_id', 'tau']].copy()
            frame['actual'] = valid.target
            frame['p_zero'] = binary if forecast is None else forecast.zero_probability()
            if forecast is not None:
                frame['mean'] = forecast.mean
                frame['nll'] = -forecast.logpmf(valid.target)
                frame['lower_90'], frame['upper_90'] = forecast.interval()
        frame.to_csv(out/'predictions'/f'{name}_{seed}_val.csv', index=False)
        rows = []
        for tau, group in [('pooled', frame), *frame.groupby('tau')]:
            rows.append(dict(model=name, seed=seed, tau=tau, split='val',
                             fit_predict_seconds=time.monotonic()-started,
                             selected_epoch=selected_epoch, **score(group)))
        pd.DataFrame(rows).to_csv(out/'metrics'/f'{name}_{seed}.csv', index=False)
        print(name, seed, rows[0], flush=True)
    if args.stage == 'baselines':
        models = {k: Statistical(k) for k in ['pooled_poisson','recent_poisson','ewma_poisson',
                                             'seasonal_poisson','shrinkage_nb']}
        models.update(boosted_poisson=BoostedCounts(), direct_churn=DirectChurn())
        for name, model in models.items():
            started=time.monotonic(); model.fit(train)
            joblib.dump(model, out/'models'/f'{name}.joblib')
            save(name, 42, started, binary=model.predict_zero(valid) if name=='direct_churn' else None,
                 forecast=model.predict(valid) if name!='direct_churn' else None)
        import baseline
        from evaluate import evaluate, align
        for name in ['constant','logistic','bce','nb','zinb']:
            for seed in (args.seeds if name not in ('constant','logistic') else [42]):
                started=time.monotonic()
                pred=baseline.predict(name, 'val', seed)
                (ROOT/'predictions').mkdir(exist_ok=True)
                pred.to_csv(ROOT/'predictions'/f'{name}_val_{seed}.csv', index=False)
                aligned=align(vy.assign(customer_id=vy.customer_id.astype('int64')), pred)
                frame=pred[['customer_id','tau']].copy()
                frame['actual'],frame['p_zero']=aligned.n.to_numpy(),aligned.p0.to_numpy()
                if 'nll' in aligned:
                    frame['nll'],frame['mean']=aligned.nll.to_numpy(),aligned.mean_n.to_numpy()
                    d=nbinom(pred.k, pred.k/(pred.k+pred.mu))
                    pi=pred.pi.to_numpy() if 'pi' in pred else np.zeros(len(pred))
                    for col,q in [('lower_90',.05),('upper_90',.95)]:
                        adjusted=(q-pi)/(1-pi)
                        frame[col]=np.where(q<=pi,0,d.ppf(np.clip(adjusted,0,1)))
                save('colleague_'+name, seed, started, frame=frame)
    else:
        from .models.neural import GRUCounts
        for name, shared, distribution in [('gru_poisson',False,'poisson'),('gru_nb',False,'nb'),
                                            ('gru_shared_nb',True,'nb')]:
            for seed in args.seeds:
                started=time.monotonic()
                print(f'Training {name} seed={seed}', flush=True)
                model=GRUCounts(shared=shared, distribution=distribution, seed=seed, epochs=args.epochs)
                model.fit(train, validation=valid)
                model.save(out/'models'/f'{name}_{seed}.pt')
                pd.DataFrame(model.training_history).to_csv(out/'training'/f'{name}_{seed}.csv',index=False)
                forecast=model.predict(valid)
                save(name,seed,started,forecast=forecast,selected_epoch=model.best_epoch)
                # Check the persisted checkpoint reproduces exactly the prediction.
                restored=GRUCounts.load(out/'models'/f'{name}_{seed}.pt')
                np.testing.assert_allclose(restored.predict(valid).mean, forecast.mean, rtol=0, atol=0)
    config=dict(stage=args.stage,seeds=args.seeds,epochs=args.epochs,selection='validation count NLL for GRU checkpoint; fixed defaults otherwise',
                split='val',test_evaluated=False,python=platform.python_version(),
                versions={k:version(k) for k in ['numpy','pandas','scipy','scikit-learn','torch']},
                git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                inputs='90 daily counts; shared GRU additionally uses contemporaneous leave-self-out eligible cohort mean and 7-day phase',
                context_note='Constructed from complete Gender v1 snapshots; no target counts used',
                train_samples=len(train.target),validation_samples=len(valid.target))
    (out/f'config_{args.stage}.json').write_text(json.dumps(config,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
