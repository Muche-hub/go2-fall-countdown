"""models.py - the ONLY part that differs between the two models.

Both models take the same input: a standardized 2 s window (B, win, 33),
and give the same output: one logit per box (B, n_box). sigmoid(logit) = danger rate of that box.

  LSTMModel      reads the window step by step with memory, last memory -> linear layer -> n_box logits
  LogisticModel  turns the window into hand-made summaries -> (standardized) -> linear layer -> n_box logits
                 = one logistic regression per box, all sharing the same inputs
"""
import math

import torch
import torch.nn as nn

FEATURE_STATS = ["last", "mean_short", "std_short", "min_short", "max_short", "mean_long"]


def summary_features(x, short):
    """x: (B, W, C) -> (B, 6C): last value; mean, std, min, max over the last `short` steps; mean over the whole window."""
    s = x[:, -short:]
    return torch.cat([x[:, -1], s.mean(1), s.std(1, unbiased=False), s.amin(1), s.amax(1), x.mean(1)], dim=1)


class LSTMModel(nn.Module):
    def __init__(self, n_in, n_box, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, n_box)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class LogisticModel(nn.Module):
    def __init__(self, n_in, n_box, short=25, clip=10.0):
        super().__init__()
        self.short, self.clip = short, clip
        n_feat = len(FEATURE_STATS) * n_in
        # feature standardization: fitted on TRAINING windows (see fit_feature_standardizer), saved with the model
        self.register_buffer("feat_mean", torch.zeros(n_feat))
        self.register_buffer("feat_std", torch.ones(n_feat))
        self.head = nn.Linear(n_feat, n_box)

    def features(self, x):
        return summary_features(x, self.short)

    def forward(self, x):
        f = (self.features(x) - self.feat_mean) / self.feat_std
        return self.head(f.clamp(-self.clip, self.clip))

    @torch.no_grad()
    def fit_feature_standardizer(self, batches):
        """batches: iterable of (B, W, C) training windows."""
        s1 = s2 = None; n = 0
        for x in batches:
            f = self.features(x).double()
            s1 = f.sum(0) if s1 is None else s1 + f.sum(0)
            s2 = (f * f).sum(0) if s2 is None else s2 + (f * f).sum(0)
            n += f.shape[0]
        mean = s1 / n
        std = (s2 / n - mean ** 2).clamp(min=0).sqrt()
        std[std < 1e-6] = 1.0
        self.feat_mean.copy_(mean.float())
        self.feat_std.copy_(std.float())


def build_model(name, n_in, n_box, a):
    if name == "lstm":
        return LSTMModel(n_in, n_box, hidden=a.hidden, layers=a.layers, dropout=a.dropout)
    if name == "logreg":
        return LogisticModel(n_in, n_box, short=a.short)
    raise ValueError(f"unknown model {name}")


@torch.no_grad()
def init_output_bias(model, rate):
    """Start every box at the average danger rate of the training data (log-odds),
    so training does not waste its first steps learning that falls are rare."""
    rate = min(max(rate, 1e-6), 1 - 1e-6)
    model.head.bias.fill_(math.log(rate / (1 - rate)))


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
