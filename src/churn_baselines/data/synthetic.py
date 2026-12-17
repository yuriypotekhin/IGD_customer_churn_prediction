"""Synthetic fixture, never a source of reported banking conclusions."""
import numpy as np
import pandas as pd


def generate(seed=42, clients=80, days=720):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=days)
    rows = []
    for client in range(clients):
        rate = rng.gamma(1.5, .12)
        for i, date in enumerate(dates):
            season = 1 + .25*np.sin(2*np.pi*i/7)
            decline = .15 if client % 4 == 0 and i > 400 else 1
            n = rng.poisson(rate*season*decline)
            rows.extend((str(client), date+pd.Timedelta(hours=12)) for _ in range(n))
    return pd.DataFrame(rows, columns=["client_id", "timestamp"])
