"""Fixed controls for the same validation/test protocol. No labels from the requested split."""
import argparse
import time
import numpy as np
import pandas as pd

from baseline import predict
from benchmark import KEY, FEATURES, inputs, training_set
from igd import OUT, SEEDS


def run(split, directory=OUT):
    directory.mkdir(parents=True, exist_ok=True)
    train, x = training_set(), inputs(split)
    for model in ["constant", "logistic", "bce", "nb", "zinb", "catboost"]:
        for seed in SEEDS if model not in ["constant", "logistic"] else [42]:
            start = time.monotonic()
            if model == "catboost":
                from catboost import CatBoostClassifier
                cb = CatBoostClassifier(iterations=500, learning_rate=.05, depth=6,
                    thread_count=1, random_seed=seed, verbose=False, allow_writing_files=False)
                weight = directory/f"{model}_{seed}.cbm"
                if split == "val":
                    cb.fit(train[FEATURES], train.y)
                    cb.save_model(str(weight))
                else:
                    cb.load_model(str(weight))
                pred = x[KEY].copy()
                pred["p0"] = cb.predict_proba(x[FEATURES], thread_count=1)[:, 1]
            else:
                # The reference API trains only on train, with fixed epoch budget and seed.
                pred = predict(model, split, seed)
            np.testing.assert_array_equal(pred[KEY].to_numpy(), x[KEY].to_numpy())
            pred.to_csv(directory/f"{model}_{seed}_fixed_{split}.csv.gz", index=False,
                        float_format="%.16g")
            print(model, seed, split, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val","test"], default="val")
    run(p.parse_args().split)
