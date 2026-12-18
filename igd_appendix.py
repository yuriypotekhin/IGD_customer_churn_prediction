"""Score the colleague's additional models with the same pooled benchmark metrics."""
import numpy as np
import pandas as pd
from scipy.stats import poisson

from evaluate import align
from benchmark import KEY

PREVIOUS = ("pooled_poisson","recent_poisson","ewma_poisson","seasonal_poisson",
            "shrinkage_nb","boosted_poisson","direct_churn","gru_poisson","gru_nb","gru_shared_nb")


def previous_files(directory, split):
    for name in PREVIOUS:
        for seed in ((42,43,44) if name.startswith("gru_") else (42,)):
            yield name,seed,directory/"previous"/f"{name}_{seed}_{split}.csv.gz"


def previous_runs(directory, split, labels, x, published, scored, add_intervals):
    rows = []
    for name,seed,file in previous_files(directory,split):
        pred = pd.read_csv(file,float_precision="round_trip")
        record, = [r for r in published if r["model"]==name and int(r["seed"])==seed
                   and r["tau"]=="pooled"]
        if set(pred.columns)==set(KEY+["mu"]):
            mu = pred.mu.to_numpy()
            if not (np.isfinite(mu)&(mu>0)).all():
                raise ValueError("Invalid Poisson parameter")
            pd.testing.assert_frame_equal(pred[KEY],labels[KEY])
            df = align(labels,pred[KEY].assign(p0=np.exp(-mu)))
            df["mean_n"] = mu
            df["nll"] = -poisson.logpmf(df.n,mu)
            lo,hi = poisson.ppf(.05,mu),poisson.ppf(.95,mu)
            df["covered"] = (df.n>=lo)&(df.n<=hi)
            df["width"] = hi-lo
        else:
            df = align(labels,pred)
            if "k" in df:
                add_intervals(df)
        stats = scored(df)
        item = dict(model=name,seed=seed,pooled=stats,
                    dates={str(day):scored(part) for day,part in df.groupby("tau")},
                    recent=scored(df[x.c30>0]))
        if record["selected_epoch"]:
            item["epoch"] = int(float(record["selected_epoch"]))
        if split=="val":
            item["change_vs_published"] = {k:stats[k]-float(record[k])
                                           for k in ("AP","ROC_AUC","Brier","NLL_count") if k in stats}
        rows.append(item)
    return rows


def previous_table(rows):
    lines = ["", "## Дополнительные модели из серии коллеги", "",
             "Веса GRU восстановлены обучением до опубликованной эпохи по NLL для каждого seed. "
             "Возможны отличия из-за версий библиотек. Пять общих контролей уже учтены в основной таблице. "
             "Для моделей Пуассона NLL вычислен по точной пуассоновской вероятности.", ""]
    validation = "change_vs_published" in rows[0]
    cols = ["Метод","AP ↑","ROC-AUC ↑","Brier ↓","NLL ↓","Эпохи"]
    if validation:
        cols.append("ΔAP к публикации")
    lines.extend(["| "+" | ".join(cols)+" |", "|"+"---|"*len(cols)])
    def fmt(x):
        return "—" if pd.isna(x) else f"{x:.6f}".replace(".",",")
    for model in PREVIOUS:
        runs = [r for r in rows if r["model"]==model]
        data = pd.DataFrame([r["pooled"] for r in runs]).mean()
        values = [model,*[fmt(data.get(k)) for k in ("AP","ROC_AUC","Brier","NLL_count")],
                  "/".join(str(r.get("epoch","фикс.")) for r in runs)]
        if validation:
            values.append(fmt(np.mean([r["change_vs_published"]["AP"] for r in runs])))
        lines.append("| "+" | ".join(values)+" |")
    return "\n".join(lines)+"\n"
