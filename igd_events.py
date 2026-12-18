"""Gender v1: build time-ordered purchase tokens without reading future labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark import RAW, HASHES, PURCHASE, DATA, digest

EVENTS = DATA / "event_inputs.npz"


def build():
    source = RAW/"transactions.csv.gz"
    if digest(source) != HASHES[source.name]:
        raise ValueError("Wrong transaction archive")
    rows = []
    repaired = 0
    for frame in pd.read_csv(source, usecols=["customer_id","tr_datetime","tr_type","mcc_code","amount"],
                             chunksize=250000):
        df = frame.loc[frame.tr_type.isin(PURCHASE) & (frame.amount < 0)].copy()
        times = df.pop("tr_datetime").str.partition(" ")
        day = times[0].astype(int)
        hms = times[2].str.split(":", expand=True).astype(int)
        # Gender contains :60 in anonymized times. Keep the published day
        # and clip each field to its last valid unit before computing gaps.
        clipped = hms.clip(lower=0, upper=[23,59,59], axis=1)
        repaired += int((clipped != hms).any(axis=1).sum())
        second = clipped[0]*3600+clipped[1]*60+clipped[2]
        if not second.between(0,86399).all():
            raise ValueError("Invalid clock time")
        df["when"] = (day*86400+second).astype("int32")
        rows.append(df.drop(columns="tr_type"))
    events = pd.concat(rows, ignore_index=True).sort_values(["customer_id","when"])
    assert len(events) == 2745254
    # Fit the vocabulary on inputs up to the last training cutoff, including no later days.
    known = events.when < 277*86400
    vocab = np.unique(events.mcc_code[known])
    mcc = pd.Index(vocab).get_indexer(events.mcc_code)+1  # 0 = unseen
    np.savez(EVENTS, ids=events.customer_id.to_numpy(np.int64), when=events.when.to_numpy(),
             mcc=mcc.astype(np.int32), amount=np.log1p(-events.amount.to_numpy()).astype("float32"),
             vocab=vocab)
    print("times clipped",repaired,"events",len(events),"known MCC",len(vocab),flush=True)


class Events:
    def __init__(self):
        with np.load(EVENTS) as data:
            self.classes = len(data["vocab"])+1
            self.mcc = data["mcc"]
            self.amount = data["amount"]
            self.seconds = data["when"]
            self.key = data["ids"]*1000 + self.seconds//86400

    def bounds(self, frame, pretrain=False, limit=256):
        customer = frame.customer_id.to_numpy(dtype=np.int64)
        if pretrain:
            customer = np.unique(customer)
            start = customer*1000
            stop = start+277
        else:
            stop = customer*1000 + frame.tau.to_numpy()
            start = stop-90
        hi = np.searchsorted(self.key, stop)
        lo = np.searchsorted(self.key, start)
        if pretrain:
            valid = hi-lo >= 2
            return lo[valid], hi[valid]
        np.testing.assert_array_equal(hi-lo,frame.c90)
        return np.maximum(lo,hi-limit), hi

    def batch(self, lo, hi):
        # The first gap is reset so there is no information from outside the window.
        size = hi-lo
        offset = np.arange(size.max())
        idx = lo[:,None]+np.minimum(offset[None,:],size[:,None]-1)
        ts = self.seconds[idx]
        delta = np.diff(ts,axis=1,prepend=ts[:, :1])
        values = np.stack([(self.amount[idx]-9.)/2., np.log1p(delta/3600.)/3.,
                           np.log1p((ts-ts[:, :1])/86400.)/4.], axis=-1)
        return self.mcc[idx].astype(np.int64), values.astype(np.float32), size


if __name__ == "__main__":
    build()
    from benchmark import inputs
    events = Events()
    for split in ("train","val"):
        lo,hi = events.bounds(inputs(split))
        print(split,len(lo),np.mean(hi-lo),int(np.sum(hi-lo == 256)))
