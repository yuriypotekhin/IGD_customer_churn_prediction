"""python -m churn_baselines.run --synthetic --neural --output results/demo"""
import argparse
import json
from pathlib import Path
import platform
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
from .data.panel import load_purchases, make_samples, temporal_split
from .data.synthetic import generate
from .models.statistical import Statistical
from .models.tabular import BoostedCounts, DirectChurn
from .evaluation import evaluate, churn_metrics


def main():
    parser = argparse.ArgumentParser(__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--purchases")
    source.add_argument("--prepared", help="Teammate data/v1 directory")
    parser.add_argument("--client-column", default="customer_id")
    parser.add_argument("--cutoff-column", default="tau")
    parser.add_argument("--target-column", default="n")
    for name in ("observation-start", "observation-end", "validation-start", "test-start"):
        parser.add_argument("--"+name)
    parser.add_argument("--output", default="results/run")
    parser.add_argument("--neural", action="store_true")
    parser.add_argument("--split", choices=["validation", "test"],
                        help="Default: validation for real data; both for synthetic checks")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    context_available = True
    if args.prepared:
        from .data.prepared import load_prepared
        parts, context_available = load_prepared(args.prepared, args.client_column,
                                                 args.cutoff_column, args.target_column)
        seen = set(parts["train"].metadata.client_id) | set(parts["validation"].metadata.client_id)
        unseen = np.array(sorted(set(parts["test"].metadata.client_id)-seen))
        bounds = None
    else:
        if args.synthetic:
            purchases = generate(seed=args.seed)
            bounds = ["2020-01-01", "2021-12-21", "2021-06-01", "2021-09-01"]
        else:
            purchases = load_purchases(args.purchases)
            bounds = [args.observation_start, args.observation_end, args.validation_start, args.test_start]
            if any(x is None for x in bounds):
                parser.error("Real data require explicit observation and split dates")
        clients = np.array(sorted(purchases.client_id.unique()))
        rng = np.random.default_rng(args.seed)
        unseen = rng.choice(clients, max(1, int(np.ceil(.15*len(clients)))), replace=False)
        samples = make_samples(purchases, *bounds[:2], excluded_context_clients=unseen)
        parts = temporal_split(samples, *bounds[2:])
        for split in ("train", "validation"):
            parts[split] = parts[split].subset(~parts[split].metadata.client_id.isin(unseen))
    if any(not len(s.target) for s in parts.values()):
        raise ValueError("Empty split")
    models = {k: Statistical(k) for k in ("pooled_poisson", "recent_poisson", "ewma_poisson",
              "seasonal_poisson", "shrinkage_nb")}
    models["boosted_poisson"] = BoostedCounts()
    models["direct_churn"] = DirectChurn()
    if args.neural:
        from .models.neural import GRUCounts
        models["gru_personal"] = GRUCounts(epochs=args.epochs, seed=args.seed)
        if context_available:
            models["gru_shared"] = GRUCounts(shared=True, epochs=args.epochs, seed=args.seed)
        else:
            print("Skipping gru_shared: prepared NPZ needs causal context_counts", flush=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    eval_splits = ([args.split] if args.split else
                   ["validation", "test"] if args.synthetic else ["validation"])
    rows, predictions = [], []
    for name, model in models.items():
        print(f"Fitting {name}", flush=True)
        model.fit(parts["train"])
        for split in eval_splits:
            s = parts[split]
            direct = name == "direct_churn"
            f = None if direct else model.predict(s)
            p = model.predict_zero(s) if direct else f.zero_probability()
            pred = s.metadata.copy()
            pred["model"], pred["split"] = name, split
            pred["cohort"] = np.where(pred.client_id.isin(unseen), "unseen", "seen")
            pred["actual"], pred["p_zero"] = s.target, p
            if f is not None:
                pred["mean"] = f.mean
                pred["lower_90"], pred["upper_90"] = f.interval()
            predictions.append(pred)
            for cohort in ("all", "seen", "unseen"):
                mask = np.ones(len(s.target), dtype=bool) if cohort == "all" else pred.cohort.eq(cohort).to_numpy()
                if not mask.any():
                    continue
                ss = s.subset(mask)
                metrics = churn_metrics(ss.target, p[mask]) if direct else evaluate(ss, model.predict(ss))
                rows.append(dict(model=name, split=split, cohort=cohort, samples=int(mask.sum()),
                                 zero_share=float((ss.target == 0).mean()), **metrics))
    pd.DataFrame(rows).to_csv(output/"metrics.csv", index=False)
    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(output/"predictions.csv", index=False)
    aggregate = (pred.dropna(subset=["mean"]).groupby(["model", "split", "cutoff", "cohort"])
                 [["actual", "mean"]].sum().reset_index())
    aggregate["absolute_error"] = abs(aggregate.actual-aggregate["mean"])
    aggregate.to_csv(output/"aggregate.csv", index=False)
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "torch"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    config = dict(vars(args), resolved_dates=bounds, heldout_clients=unseen.tolist(),
                  python=platform.python_version(), packages=versions, context_available=context_available,
                  split_samples={k: len(v.target) for k, v in parts.items()},
                  note="SYNTHETIC: infrastructure check only" if args.synthetic else "Canonical purchases supplied by user")
    (output/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).query("cohort == 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
