"""Audit and summarize the Gender IGD runs. Only aggregate values go into docs."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from benchmark import ROOT, DATA, EXPECTED, KEY, inputs
from evaluate import align, metrics
from igd_appendix import previous_files, previous_runs, previous_table

OUT = ROOT / "results" / "igd"
DOC = ROOT / "docs" / "igd"
MODELS = {
    "constant": "Доля пауз на train", "logistic": "Логистическая регрессия",
    "bce": "MLP BCE", "nb": "MLP NB", "zinb": "MLP ZINB",
    "catboost": "CatBoost BCE", "C1": "GRU BCE", "C2": "GRU NB",
    "D1": "GRU ZINB", "D2": "GRU ZINB с расширенной головой",
    "D3": "IGD GRU без фона", "D4": "IGD GRU с трендом",
    "D4s": "IGD GRU с трендом и сезонностью", "D5": "D4 без GRU",
    "D6": "IGD с компактным HT", "D6c": "IGD с обычным Transformer",
    "D7": "IGD с HT и длинной историей", "D7off": "D7 без HT",
    "D7c": "D7 с обычным Transformer",
    "D7flat": "D7 без фона", "D7bce": "HT и признаки D7 с BCE",
}
PAIRS = [
    ("zinb","bce"), ("D1","C1"), ("D1","C2"), ("D1","zinb"),
    ("D2","D1"), ("D3","D2"), ("D4","D3"), ("D4s","D4"),
    ("D4","D5"), ("D6","D6c"), ("D6","D4"), ("D6","D5"),
    ("D7","D7off"), ("D7","D7c"), ("D7","D7flat"), ("D7","D7bce"), ("D7","D6"),
    ("D7","D4s"), ("D7","zinb"), ("D7","bce"), ("D4s","bce"), ("D4s","zinb")
]


def selections():
    for model in MODELS:
        for seed in ((42,) if model in ("constant","logistic") else (42,43,44)):
            if model[0].islower():
                yield model, seed, "fixed"
            else:
                yield model, seed, "AP"
                if model not in ("C1","D7bce"):
                    yield model, seed, "NLL_count"


def top_decile(df):
    top = pd.concat([part.sort_values(["p0","customer_id"], ascending=[False,True])
                     .head(int(np.ceil(len(part)/10))) for _,part in df.groupby("tau")])
    return dict(precision10=top.y.mean(), recall10=top.y.sum()/df.y.sum(),
                lift10=top.y.mean()/df.y.mean())


def add_intervals(df):
    k, mu = df.k.to_numpy(), df.mu.to_numpy()
    pi = df.pi.to_numpy() if "pi" in df else 0.
    def quantile(q):
        levels = np.maximum(0,(q-pi)/(1-pi))
        return np.maximum(0,nbinom.ppf(levels,k,k/(k+mu)))
    low, high = quantile(.05), quantile(.95)
    df["covered"] = (df.n >= low) & (df.n <= high)
    df["width"] = high-low


def scored(df):
    values = dict(**metrics(df), prevalence=df.y.mean(), **top_decile(df))
    if "mean_n" in df:
        values.update(MAE_count=(df.n-df.mean_n).abs().mean(),
                      actual_total=int(df.n.sum()), expected_total=df.mean_n.sum(),
                      coverage90=df.covered.mean(), width90=df.width.mean())
    return values


def rank_info(prob, y, clients):
    order = np.argsort(-prob)
    last = np.flatnonzero(np.r_[np.diff(prob[order]) != 0,True])
    return clients[order], y[order], last


def weighted_ap(info, multiplicities):
    clients, y, last = info
    w = multiplicities[clients]
    tp = np.cumsum(w*y)[last]
    selected = np.cumsum(w)[last]
    precision = tp / np.maximum(selected,1)
    return (np.diff(tp,prepend=0)*precision).sum()/tp[-1]


def bootstrap(labels, probs, nll, repetitions):
    clients, unique = pd.factorize(labels.customer_id)
    y = labels.y.to_numpy()
    orders = {m:[rank_info(p,y,clients) for p in probs[m]]
              for m in sorted(set(sum(PAIRS,())))}
    runs = {m:np.empty(repetitions) for m in orders}
    names = sorted(nll)
    nll_mat = np.array([np.mean(nll[m],axis=0) for m in names])
    nll_runs = np.empty((len(names),repetitions))
    rng = np.random.default_rng(20261217)
    for i in range(repetitions):
        counts = np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))
        for m, collection in orders.items():
            runs[m][i] = np.mean([weighted_ap(info,counts) for info in collection])
        w = counts[clients]
        nll_runs[:,i] = (nll_mat*w).sum(1)/w.sum()
    return dict(AP=runs,NLL_count=dict(zip(names,nll_runs)))


def scan(split, directory=OUT):
    labels = pd.read_csv(DATA/f"{split}_labels.csv")
    x = inputs(split)
    pd.testing.assert_frame_equal(x[KEY],labels[KEY])
    assert (len(labels), labels.y.sum()) == EXPECTED[split]
    np.testing.assert_array_equal(labels.y,labels.n==0)
    rows, probs, nll = [], {}, {}
    previous = json.loads((ROOT/"docs/validation/metrics_all.json").read_text())
    for m,s,rule in selections():
        prefix = f"{m}_{s}"
        path = directory/f"{prefix}_{rule}_{split}.csv.gz"
        frame = align(labels,pd.read_csv(path,float_precision="round_trip"))
        if "nll" in frame:
            add_intervals(frame)
        stats = scored(frame)
        info = dict(model=m, seed=s, rule=rule)
        if rule != "fixed":
            hist = pd.read_csv(directory/f"{prefix}_history.csv")
            assert hist.epoch.tolist()==list(range(1,21))
            best = hist.loc[hist.AP.idxmax() if rule=="AP" else hist.NLL_count.idxmin()]
            info.update(epoch=int(best.epoch),head_or_joint_seconds=float(hist.seconds.iloc[-1]))
            if split=="val":
                for metric in ("AP","ROC_AUC","Brier","NLL_count","RMSE_count"):
                    if metric in stats:
                        np.testing.assert_allclose(stats[metric],best[metric],rtol=1e-8,atol=1e-9)
        elif split=="val" and m!="catboost":
            prior, = [v for v in previous if v["model"]=="colleague_"+m and
                      v["tau"]=="pooled" and int(v["seed"])==s]
            for metric in ("AP","ROC_AUC","Brier","NLL_count"):
                if metric in stats:
                    np.testing.assert_allclose(stats[metric],float(prior[metric]),atol=1e-7)
        if rule!="NLL_count":
            probs.setdefault(m,[]).append(frame.p0.to_numpy())
        if rule!="AP" and "nll" in frame:
            nll.setdefault(m,[]).append(frame.nll.to_numpy())
        info["pooled"] = stats
        info["dates"] = {str(day):scored(part) for day,part in frame.groupby("tau")}
        info["recent"] = scored(frame[x.c30>0])
        rows.append(info)
    return rows, labels, probs, nll


def summary(rows, rule, subset="pooled"):
    result = {}
    for model in MODELS:
        runs = [r for r in rows if r["model"]==model and r["rule"] in (rule,"fixed")
                and rule in r["pooled"]]
        if not runs:
            continue
        data = pd.DataFrame([r[subset] if subset in r else r["dates"][subset] for r in runs])
        result[model] = dict(data.mean())
        result[model]["sd"] = data[rule].std() if len(data)>1 else None
        result[model]["epochs"] = "/".join(str(r.get("epoch","")) for r in runs) if "epoch" in runs[0] else "фикс."
    return result


def compare(rows, samples):
    out = []
    for metric, draws in samples.items():
        means = summary(rows,metric)
        for a,b in PAIRS:
            if a not in draws or b not in draws:
                continue
            lo,hi = np.quantile(draws[a]-draws[b],[.025,.975])
            out.append(dict(first=a,second=b,metric=metric,delta=means[a][metric]-means[b][metric],
                            low=lo,high=hi))
    return out


def render(split, rows, labels, intervals, repetitions):
    # Every numeric row in a table uses the same checkpoint for all columns.
    def fmt(x):
        return "—" if x is None else f"{x:.5f}".replace(".",",")
    def table(headers):
        lines.extend(["","| "+" | ".join(headers)+" |", "|"+"---|"*len(headers)])
    def line(*values):
        lines.append("| "+" | ".join(str(x) for x in values)+" |")
    dates = list(rows[0]["dates"])
    title = "Валидация" if split=="val" else "Финальный тест"
    lines = [f"# Gender v1 · IGD · {title}","",
        f"В выборке {len(labels):,} снимков и {labels.customer_id.nunique():,} уникальных клиентов. ".replace(","," ")
        + f"Пауза в покупках на 30 дней встречается в {labels.y.sum():,} снимках ".replace(","," ")
        + f"({labels.y.mean():.2%}). ".replace(".",",",1) +
        "Пауза не доказывает окончательный уход.",
        "", "Сначала считаем метрики на объединённых снимках, затем усредняем по seed 42, 43 и 44. "
        "SD показывает выборочное стандартное отклонение по трём запускам. "
        "Константа и логистическая регрессия детерминированы. "
        "Эпохи указаны в порядке seed. Для каждой таблицы все метрики строки посчитаны по одним весам."]
    if split=="val":
        lines.extend(["","**Это результаты валидации.** Выбор лучшей из 20 эпох по этим же данным "
                     "может завысить качество относительно моделей с фиксированным бюджетом. "
                     "Тестовые метрики здесь не рассчитываются."])
    lines.extend(["","## Вероятность паузы","",
        "Выбор по максимуму AP на валидации. В топ-10% попадают снимки с наибольшим риском "
        "на каждой дате отдельно, с округлением вверх. При равенстве выше ставится меньший ID. "
        "Для константы отбор произволен."])
    ap = summary(rows,"AP")
    table(["Код","Модель","AP ↑","SD","ROC-AUC ↑","Brier ↓","Precision@10%","Recall@10%","Эпохи"])
    for m,d in sorted(ap.items(),key=lambda item:-item[1]["AP"]):
        line(m,MODELS[m],*(fmt(d[k]) for k in ("AP","sd","ROC_AUC","Brier","precision10","recall10")),d["epochs"])
    lines.extend(["","## Распределение покупок","",
        "Выбор по минимуму NLL на валидации. Для числа покупок используем математическое ожидание. "
        "Покрытие и ширина относятся к интервалу между квантилями 5% и 95% включительно."])
    dist = summary(rows,"NLL_count")
    table(["Код","NLL ↓","SD","MAE ↓","RMSE ↓","Покрытие","Ширина","AP","Эпохи"])
    for m,d in sorted(dist.items(),key=lambda item:item[1]["NLL_count"]):
        line(m,*(fmt(d[k]) for k in ("NLL_count","sd","MAE_count","RMSE_count","coverage90","width90","AP")),d["epochs"])
    lines.extend(["","## Срезы по датам и активности","",
        "Последний столбец AP оставляет только клиентов с покупками за 30 дней до снимка. "
        "Суммы относятся к клиентам, включённым в прогноз на соответствующую дату. "
        "Для AP и суммы использованы веса из соответствующих таблиц выше."])
    per = [summary(rows,"AP",d) for d in dates]
    totals = [summary(rows,"NLL_count",d) for d in dates]
    recent = summary(rows,"AP","recent")
    table(["Код",*[f"AP {day}" for day in dates],"AP при c30 > 0",*[f"Сумма {day}" for day in dates]])
    line("Факт",*(["—"]*(len(dates)+1)),*labels.groupby("tau").n.sum().tolist())
    for m in ap:
        line(m,*(fmt(d[m]["AP"]) for d in per),fmt(recent[m]["AP"]),
             *(round(d[m]["expected_total"]) if m in d else "—" for d in totals))
    lines.extend(["","## Парные разности","",
        f"Бутстреп по клиентам, {repetitions} повторов. В каждом повторе сохраняем все даты выбранного "
        "клиента и одинаковую выборку для моделей. Берём среднее метрик по seed. "
        "Указаны разность первой и второй модели и 95%-й процентильный интервал. "
        "Для AP лучше положительная разность, для NLL лучше отрицательная. "
        "Интервалы условны на датах и выбранных весах, без поправки на множественные сравнения."])
    table(["Сравнение","Метрика","Разность","Нижняя граница","Верхняя граница"])
    for d in intervals:
        line(d["first"]+" − "+d["second"],d["metric"],*(fmt(d[k]) for k in ("delta","low","high")))
    return "\n".join(lines)+"\n"


def main(split, repetitions):
    # Check that every model has exported predictions before loading any labels.
    files = [OUT/f"{m}_{s}_{r}_{split}.csv.gz" for m,s,r in selections()]
    files.extend(f for _,_,f in previous_files(OUT,split))
    missing = [f.name for f in files if not f.exists() or not f.stat().st_size]
    if missing:
        raise FileNotFoundError(missing)
    rows, labels, probs, nll = scan(split)
    published = json.loads((ROOT/"docs/validation/metrics_all.json").read_text())
    old = previous_runs(OUT,split,labels,inputs(split),published,scored,add_intervals)
    print("Validated files",len(rows)+len(old),flush=True)
    intervals = compare(rows,bootstrap(labels,probs,nll,repetitions))
    DOC.mkdir(parents=True,exist_ok=True)
    (DOC/f"{split}.md").write_text(render(split,rows,labels,intervals,repetitions)+previous_table(old))
    data = dict(split=split, repetitions=repetitions, intervals=intervals, runs=rows, previous=old)
    (DOC/f"{split}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",choices=("val","test"),default="val")
    parser.add_argument("--repetitions",type=int,default=1000)
    args = parser.parse_args()
    main(args.split,args.repetitions)
