"""Gender v1: pinned download, temporal splits and deterministic model inputs."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
DATA = ROOT / 'data' / 'v1'
REV = 'abfb4335b86fd21470ad4d40c507aa326164f821'
URL = f'https://huggingface.co/datasets/pytorch-lifestream/transactions-gender/resolve/{REV}'
HASHES = {
    'transactions.csv.gz': '66cacd47e7d127bd234d1a8db515958a30229103cf9a7d3c06651070061a6892',
    'tr_types.csv': '450578e49a4b434aee6f63a4f4b747fa55549862fe690b815ddf1b54d274cf43',
}
PURCHASE = (1000, 1010, 1100, 1110, 1200, 1210)
CUTS = {'train': (97, 127, 157, 187, 217, 247, 277), 'val': (307, 337), 'test': (367, 397, 427)}
EXPECTED = {'train': (83567, 10176), 'val': (25344, 2927), 'test': (38954, 4364)}
KEY = ['customer_id', 'tau']
FEATURES = ['recency', 'c7', 'c30', 'c60', 'c90', 'days30', 'days90']


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        path = RAW / name
        source = path if path.exists() else RAW / (name + '.part')
        if not path.exists():
            print('Downloading', name, flush=True)
            with urlopen(f'{URL}/{name}', timeout=180) as response, source.open('wb') as f:
                shutil.copyfileobj(response, f)
        if digest(source) != expected:
            raise ValueError(f'SHA256 mismatch: {source}. Check the file and retry.')
        if source != path:
            source.replace(path)


def read_counts():
    # Keep real client IDs. Day 0 and zero-purchase days are both meaningful.
    frames = []
    cols = ['customer_id', 'tr_datetime', 'tr_type', 'amount']
    for chunk in pd.read_csv(RAW / 'transactions.csv.gz', usecols=cols, chunksize=250_000):
        keep = chunk.tr_type.isin(PURCHASE) & (chunk.amount < 0)
        df = chunk.loc[keep, ['customer_id', 'tr_datetime']].copy()
        df['day'] = df.pop('tr_datetime').str.partition(' ')[0].astype('int16')
        frames.append(df)
    events = pd.concat(frames, ignore_index=True)
    ids, index = np.unique(events.customer_id.to_numpy(), return_inverse=True)
    if (len(events), len(ids), events.day.min(), events.day.max()) != (2745254, 14051, 0, 456):
        raise ValueError('Unexpected Gender dataset or purchase filter')
    counts = np.zeros((len(ids), 457), dtype=np.int32)
    np.add.at(counts, (index, events.day.to_numpy()), 1)
    return ids, counts


def snapshot(ids, counts, tau):
    if tau < 90 or tau + 30 > counts.shape[1]:
        raise ValueError('Incomplete history or horizon')
    history = counts[:, tau-90:tau]
    eligible = history.sum(1) > 0
    history = history[eligible]
    x = pd.DataFrame({
        'customer_id': ids[eligible], 'tau': tau,
        'recency': 1 + (history[:, ::-1] > 0).argmax(1),
        **{f'c{k}': history[:, -k:].sum(1) for k in (7, 30, 60, 90)},
        **{f'days{k}': (history[:, -k:] > 0).sum(1) for k in (30, 90)},
    })
    labels = x[KEY].copy()
    labels['n'] = counts[eligible, tau:tau+30].sum(1)
    labels['y'] = (labels.n == 0).astype(int)
    return x, labels, history


def prepare():
    download()
    ids, counts = read_counts()
    DATA.mkdir(parents=True, exist_ok=True)
    for split, dates in CUTS.items():
        xs, ys, histories = zip(*(snapshot(ids, counts, t) for t in dates))
        x = pd.concat(xs, ignore_index=True)
        y = pd.concat(ys, ignore_index=True)
        if x.duplicated(KEY).any() or (len(x), y.y.sum()) != EXPECTED[split]:
            raise ValueError(f'Unexpected snapshots for {split}')
        x.to_csv(DATA / f'{split}.csv', index=False)
        y.to_csv(DATA / f'{split}_labels.csv', index=False)
        np.savez_compressed(DATA / f'{split}_history.npz', counts=np.concatenate(histories),
                            customer_id=x.customer_id.to_numpy(), tau=x.tau.to_numpy())
        print(f'{split}: rows={len(x)} zeros={y.y.sum()} prevalence={y.y.mean():.5f}')


def inputs(split):
    return pd.read_csv(DATA / f'{split}.csv')


def training_set():
    return inputs('train').merge(pd.read_csv(DATA / 'train_labels.csv'), on=KEY,
                                 validate='one_to_one', how='left')


if __name__ == '__main__':
    prepare()
