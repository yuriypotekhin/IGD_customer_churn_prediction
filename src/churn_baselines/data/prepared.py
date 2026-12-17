"""Adapter for teammate's data/v1. Column names are explicit, never inferred labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from .panel import Samples


def load_prepared(directory, client_column="customer_id", cutoff_column="tau", target_column="n"):
    parts = {}
    context_available = True
    for name, stem in (("train", "train"), ("validation", "val"), ("test", "test")):
        root = Path(directory)
        frame = pd.read_csv(root/f"{stem}.csv", dtype={client_column: str})
        labels = pd.read_csv(root/f"{stem}_labels.csv", dtype={client_column: str})
        with np.load(root/f"{stem}_history.npz", allow_pickle=False) as data:
            for canonical, column in (("customer_id", client_column), ("tau", cutoff_column)):
                if canonical in data and not np.array_equal(data[canonical].astype(str), frame[column].astype(str)):
                    raise ValueError(f"{stem}: NPZ snapshot keys/order disagree with CSV")
            h = data["counts"].astype(np.float32)
            context = data["context_counts"].astype(np.float32) if "context_counts" in data else None
        if h.shape != (len(frame), 90) or len(labels) != len(frame):
            raise ValueError(f"{stem}: rows must align; counts shape must be (rows, 90)")
        if not np.isfinite(h).all() or (h < 0).any() or not np.equal(h, np.floor(h)).all():
            raise ValueError(f"{stem}: counts must be finite nonnegative integers")
        keys = [client_column, cutoff_column]
        if not set(keys).issubset(frame) or not set(keys+[target_column]).issubset(labels):
            raise ValueError(f"{stem}: expected snapshot keys {keys} and target {target_column!r}")
        if labels[keys].isna().any().any() or frame[keys].isna().any().any():
            raise ValueError("Missing snapshot keys")
        # Merge preserves feature/NPZ order while allowing arbitrary label row order.
        labels = frame[keys].merge(labels, on=keys, how="left", validate="one_to_one", indicator=True)
        if not labels["_merge"].eq("both").all():
            raise ValueError("Missing labels for snapshot keys")
        y = labels[target_column].to_numpy(dtype=np.float32)
        if not np.isfinite(y).all() or (y < 0).any() or not np.equal(y, np.floor(y)).all():
            raise ValueError("Targets must be nonnegative integer future purchase counts")
        if "y" in labels and not np.array_equal(labels["y"].to_numpy(), (y == 0).astype(int)):
            raise ValueError("Churn label y disagrees with n == 0")
        for w in (7, 30, 60, 90):
            if f"c{w}" in frame and not np.allclose(frame[f"c{w}"], h[:, -w:].sum(axis=1)):
                raise ValueError(f"{stem}: c{w} disagrees with NPZ history/order")
        meta = frame[[client_column, cutoff_column]].rename(columns={client_column: "client_id", cutoff_column: "cutoff"})
        if meta.isna().any().any() or meta.duplicated().any():
            raise ValueError(f"{stem}: missing or duplicate snapshot keys")
        if pd.api.types.is_numeric_dtype(meta.cutoff):
            if not np.equal(meta.cutoff, np.floor(meta.cutoff)).all():
                raise ValueError("tau must be an integer day offset")
            # Arbitrary common origin preserves intervals, not real calendar semantics.
            meta["cutoff"] = pd.Timestamp("2000-01-01")+pd.to_timedelta(meta.cutoff, unit="D")
        else:
            meta["cutoff"] = pd.to_datetime(meta.cutoff, errors="raise")
        meta["target_end"] = meta.cutoff+pd.Timedelta(days=30)
        if context is None:
            context_available = False
            context = np.full_like(h, np.nan)
        elif context.shape != h.shape or not np.isfinite(context).all() or (context < 0).any():
            raise ValueError("context_counts must match counts shape and contain finite nonnegative values")
        parts[name] = Samples(h, context, y, meta)
    for left, right in (("train", "validation"), ("validation", "test")):
        if parts[left].metadata.target_end.max() > parts[right].metadata.cutoff.min():
            raise ValueError(f"Targets overlap {left}/{right}: purge crossing snapshots upstream")
    return parts, context_available
