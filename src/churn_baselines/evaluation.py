import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def churn_metrics(y, p):
    label = np.asarray(y) == 0
    varied = len(np.unique(label)) == 2
    return {"churn_auc": roc_auc_score(label, p) if varied else np.nan,
            "churn_ap": average_precision_score(label, p) if varied else np.nan,
            "churn_brier": brier_score_loss(label, p)}


def evaluate(s, forecast):
    y = s.target
    lo, hi = forecast.interval()
    p = forecast.zero_probability()
    out = churn_metrics(y, p)
    threshold = np.floor(.5*s.history[:, -90:].mean(axis=1)*30)
    decreased = y <= threshold
    out.update({"nll": -forecast.logpmf(y).mean(),
                "mae": np.abs(y-forecast.mean).mean(),
                "rmse": np.sqrt(np.mean((y-forecast.mean)**2)),
                "coverage_90": np.mean((y >= lo) & (y <= hi)),
                "interval_width_90": np.mean(hi-lo),
                "drop_auc": roc_auc_score(decreased, forecast.distribution().cdf(threshold))
                    if len(np.unique(decreased)) == 2 else np.nan})
    return out
