"""Canonical purchases -> causal daily snapshots. No dataset-specific filtering here."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Samples:
    history: np.ndarray
    context: np.ndarray
    target: np.ndarray
    metadata: pd.DataFrame

    def subset(self, mask):
        mask = np.asarray(mask)
        return Samples(self.history[mask], self.context[mask], self.target[mask],
                       self.metadata.loc[mask].reset_index(drop=True))


def load_purchases(path):
    frame = pd.read_csv(path, dtype={"client_id": str})
    required = {"client_id", "timestamp"}
    if not required.issubset(frame):
        raise ValueError(f"Required columns: {required}")
    if frame[list(required)].isna().any().any():
        raise ValueError("Missing client_id or timestamp")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise", utc=True).dt.tz_convert(None)
    return frame


def make_samples(purchases, observation_start, observation_end, history_days=90,
                 horizon_days=30, stride_days=None, excluded_context_clients=()):
    """Cutoff c: features [c-history,c), label [c,c+horizon).

    Observation bounds are explicit: the last event is not proof that later zero days
    were observed. End is exclusive. Eligibility: >=1 purchase in last 90 days.
    Context is daily mean purchase count of OTHER eligible customers at cutoff.
    Memory use is O(clients * observed days); batch this for large datasets.
    """
    if history_days < 90 or horizon_days < 1 or (stride_days is not None and stride_days < 1):
        raise ValueError("history_days >= 90, horizon/stride >= 1 required")
    start, end = pd.Timestamp(observation_start), pd.Timestamp(observation_end)
    if start != start.normalize() or end != end.normalize() or end <= start:
        raise ValueError("Observation bounds must be midnight dates, start < end")
    p = purchases.copy()
    if p.empty or p[["client_id", "timestamp"]].isna().any().any():
        raise ValueError("Nonempty complete purchases required")
    p["timestamp"] = pd.to_datetime(p["timestamp"], utc=True).dt.tz_convert(None)
    if ((p.timestamp < start) | (p.timestamp >= end)).any():
        raise ValueError("Purchase outside supplied observation bounds")
    dates = pd.date_range(start, end, inclusive="left", freq="D")
    counts = (p.assign(day=p.timestamp.dt.normalize()).groupby(["client_id", "day"])
              .size().unstack(fill_value=0).reindex(columns=dates, fill_value=0))
    daily = counts.to_numpy(dtype=np.float32)
    histories, contexts, labels, metadata = [], [], [], []
    context_allowed = ~counts.index.isin(excluded_context_clients)
    cutoffs = (range(history_days, len(dates)-horizon_days+1, stride_days)
               if stride_days is not None else
               [i for i, d in enumerate(dates) if d.day == 1 and
                history_days <= i <= len(dates)-horizon_days])
    for t in cutoffs:
        eligible = np.flatnonzero(daily[:, t-90:t].sum(axis=1) > 0)
        if len(eligible) < 2:
            continue
        h = daily[eligible, t-history_days:t]
        # Leave self out; cohort membership uses only information before cutoff.
        pool = eligible[context_allowed[eligible]]
        if len(pool) < 2:
            continue
        own_in_pool = context_allowed[eligible].astype(np.float32)[:, None]
        other = (daily[pool, t-history_days:t].sum(axis=0, keepdims=True) -
                 own_in_pool*h)/(len(pool)-own_in_pool)
        histories.append(h)
        contexts.append(other)
        labels.append(daily[eligible, t:t+horizon_days].sum(axis=1))
        metadata.extend((counts.index[i], start+pd.Timedelta(days=t),
                         start+pd.Timedelta(days=t+horizon_days)) for i in eligible)
    if not histories:
        raise ValueError("Not enough history/eligible clients for snapshots")
    return Samples(np.concatenate(histories), np.concatenate(contexts), np.concatenate(labels),
                   pd.DataFrame(metadata, columns=["client_id", "cutoff", "target_end"]))


def temporal_split(samples, validation_start, test_start):
    """Purge targets crossing boundaries; train never sees a validation-day event."""
    v, t = pd.Timestamp(validation_start), pd.Timestamp(test_start)
    if v >= t:
        raise ValueError("validation_start must precede test_start")
    m = samples.metadata
    masks = {"train": m.target_end <= v,
             "validation": (m.cutoff >= v) & (m.target_end <= t),
             "test": m.cutoff >= t}
    parts = {name: samples.subset(mask) for name, mask in masks.items()}
    if any(len(s.target) == 0 for s in parts.values()):
        raise ValueError("Empty temporal split: adjust dates or observation coverage")
    return parts
