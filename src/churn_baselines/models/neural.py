"""Small CPU GRU count models, with causal rate offset and optional NB head."""
from copy import deepcopy
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score
from .distributions import CountForecast


class GRUCounts:
    def __init__(self, shared=False, epochs=20, seed=42, distribution="poisson", patience=5):
        self.shared, self.epochs, self.seed = shared, epochs, seed
        self.distribution, self.patience = distribution, patience
        if distribution not in ("poisson", "nb"):
            raise ValueError(distribution)

    def inputs(self, s):
        channels = [np.log1p(s.history)]
        if self.shared:
            if not np.isfinite(s.context).all():
                raise ValueError("Shared GRU requires causal population history")
            channels.append(np.log1p(s.context))
            days = s.metadata.cutoff.to_numpy(dtype="datetime64[D]").astype(int)
            phase = 2*np.pi*(days[:, None]+np.arange(-s.history.shape[1], 0))/7
            channels.extend([np.sin(phase), np.cos(phase)])
        return torch.tensor(np.stack(channels, axis=-1), dtype=torch.float32)

    def _initialize(self):
        self.encoder = nn.GRU(4 if self.shared else 1, 16, batch_first=True)
        self.head = nn.Linear(16, 2 if self.distribution == "nb" else 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _parameters(self, x, baseline):
        _, state = self.encoder(x)
        out = self.head(state[-1])
        mu = baseline * torch.exp(out[:, 0].clamp(-8, 8))
        k = nn.functional.softplus(out[:, 1])+1e-3 if self.distribution == "nb" else None
        return mu, k

    def _loss(self, y, mu, k):
        if k is None:
            return mu-y*torch.log(mu)+torch.lgamma(y+1)
        logsum = torch.log(k+mu)
        return -(torch.lgamma(y+k)-torch.lgamma(k)-torch.lgamma(y+1)
                 +k*(torch.log(k)-logsum)+y*(torch.log(mu)-logsum))

    @staticmethod
    def baseline(s):
        return torch.tensor(np.maximum(s.history.mean(axis=1)*30, 1e-4), dtype=torch.float32)

    def fit(self, s, validation=None):
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        self._initialize()
        params = list(self.encoder.parameters())+list(self.head.parameters())
        optimizer = torch.optim.Adam(params, lr=.003, weight_decay=1e-4)
        x, y, baseline = self.inputs(s), torch.tensor(s.target, dtype=torch.float32), self.baseline(s)
        self.losses, self.training_history = [], []
        best, best_state, stale = float("inf"), None, 0
        for epoch in range(1, self.epochs+1):
            started = time.monotonic()
            self.encoder.train(); self.head.train()
            total = 0.
            for ids in torch.randperm(len(y)).split(512):
                optimizer.zero_grad()
                mu, k = self._parameters(x[ids], baseline[ids])
                loss = self._loss(y[ids], mu, k).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 5)
                optimizer.step()
                total += loss.item()*len(ids)
            record = {"epoch": epoch, "train_nll": total/len(y)}
            self.losses.append(total/len(y))
            if validation is not None:
                forecast = self.predict(validation)
                score = float(-forecast.logpmf(validation.target).mean())
                record.update(validation_nll=score,
                              validation_ap=float(average_precision_score(validation.target == 0, forecast.zero_probability())))
                if score < best-1e-4:
                    best, stale, self.best_epoch = score, 0, epoch
                    best_state = (deepcopy(self.encoder.state_dict()), deepcopy(self.head.state_dict()))
                else:
                    stale += 1
            record["seconds"] = time.monotonic()-started
            self.training_history.append(record)
            print(f"  epoch {epoch}: {record}", flush=True)
            if validation is not None and stale >= self.patience:
                break
        if best_state is not None:
            self.encoder.load_state_dict(best_state[0]); self.head.load_state_dict(best_state[1])
        else:
            self.best_epoch = self.epochs
        return self

    def predict(self, s):
        self.encoder.eval(); self.head.eval()
        with torch.no_grad():
            means, dispersions = [], []
            x, baseline = self.inputs(s), self.baseline(s)
            for start in range(0, len(x), 512):
                mu, k = self._parameters(x[start:start+512], baseline[start:start+512])
                means.append(mu.numpy())
                if k is not None:
                    dispersions.append(k.numpy())
        return CountForecast(np.concatenate(means), np.concatenate(dispersions) if dispersions else None)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": dict(shared=self.shared, epochs=self.epochs, seed=self.seed,
                    distribution=self.distribution, patience=self.patience),
                    "encoder": self.encoder.state_dict(), "head": self.head.state_dict(),
                    "best_epoch": self.best_epoch, "training_history": self.training_history}, path)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**state["config"])
        model._initialize()
        model.encoder.load_state_dict(state["encoder"]); model.head.load_state_dict(state["head"])
        model.best_epoch, model.training_history = state["best_epoch"], state["training_history"]
        return model
