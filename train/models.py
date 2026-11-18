"""models.py - the ONLY part that differs between the models.

Both models take the same input: a standardized 2 s window (B, win, 33),
and give the same output: one logit per box (B, n_box). sigmoid(logit) = danger rate of that box.

  LSTMModel      reads the window step by step with memory, last memory -> linear layer -> n_box logits
  LogisticModel  turns the window into hand-made summaries -> (standardized) -> linear layer -> n_box logits
                 = one logistic regression per box, all sharing the same inputs
  Baselines (step 2):
  MLPModel       the SAME summaries -> small neural network (non-linear, but NO memory of the order of steps)
  TCNModel       a causal 1-D convolution network over the same window (another sequence model)
  TiltModel      a physics rule: current body tilt angle and tilt rate only -> linear -> n_box logits
                 (alarm = threshold on a weighted tilt + tilt-rate score, threshold chosen on validation)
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


class _FeatureStandardizer:
    """mixin: standardize hand-made features with statistics from TRAINING windows only."""

    @torch.no_grad()
    def fit_feature_standardizer(self, batches):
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

    def std_features(self, x):
        return ((self.features(x) - self.feat_mean) / self.feat_std).clamp(-self.clip, self.clip)


class LogisticModel(_FeatureStandardizer, nn.Module):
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
        return self.head(self.std_features(x))


class MLPModel(LogisticModel):
    """Same 6 x 33 window summaries as the logistic regression, but a 2-hidden-layer network on top."""

    def __init__(self, n_in, n_box, short=25, hidden=128, dropout=0.3):
        super().__init__(n_in, n_box, short)
        nf = len(FEATURE_STATS) * n_in
        self.head = nn.Sequential(nn.Linear(nf, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_box))


class _CausalBlock(nn.Module):
    def __init__(self, ch, k, d, dropout):
        super().__init__()
        self.pad = (k - 1) * d
        self.c1 = nn.Conv1d(ch, ch, k, dilation=d)
        self.c2 = nn.Conv1d(ch, ch, k, dilation=d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                   # x: (B, ch, T); only looks back in time
        y = self.drop(torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0)))))
        y = self.drop(torch.relu(self.c2(nn.functional.pad(y, (self.pad, 0)))))
        return torch.relu(x + y)


class TCNModel(nn.Module):
    """Causal dilated convolutions (dilations 1..32, kernel 3: sees 127 steps >= the 100-step window)."""

    def __init__(self, n_in, n_box, ch=40, dropout=0.3, k=3, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.inp = nn.Conv1d(n_in, ch, 1)
        self.blocks = nn.Sequential(*[_CausalBlock(ch, k, d, dropout) for d in dilations])
        self.head = nn.Linear(ch, n_box)

    def forward(self, x):
        y = self.blocks(self.inp(x.transpose(1, 2)))
        return self.head(y[:, :, -1])


class TiltModel(_FeatureStandardizer, nn.Module):
    """Physics baseline: tilt angle (from the gravity direction) and tilt rate (roll/pitch gyro) at the
    current step only. Needs the input standardization to recover physical units (set by train.py)."""
    G, W = slice(6, 9), slice(0, 2)                          # proj_grav xyz, gyro x/y in the signal order

    def __init__(self, n_in, n_box, clip=10.0):
        super().__init__()
        self.clip = clip
        self.register_buffer("in_mean", torch.zeros(n_in))
        self.register_buffer("in_std", torch.ones(n_in))
        self.register_buffer("feat_mean", torch.zeros(2))
        self.register_buffer("feat_std", torch.ones(2))
        self.head = nn.Linear(2, n_box)

    def features(self, x):
        raw = x[:, -1] * self.in_std + self.in_mean
        g = raw[:, self.G]
        cos = (-g[:, 2] / g.norm(dim=1).clamp(min=1e-6)).clamp(-1.0, 1.0)
        return torch.stack([torch.acos(cos), raw[:, self.W].norm(dim=1)], dim=1)

    def forward(self, x):
        return self.head(self.std_features(x))


def build_model(name, n_in, n_box, a):
    if name == "lstm":
        return LSTMModel(n_in, n_box, hidden=a.hidden, layers=a.layers, dropout=a.dropout)
    if name == "logreg":
        return LogisticModel(n_in, n_box, short=a.short)
    if name == "mlp":
        return MLPModel(n_in, n_box, short=a.short, hidden=a.hidden, dropout=a.dropout)
    if name == "tcn":
        return TCNModel(n_in, n_box, ch=a.hidden, dropout=a.dropout)
    if name == "tilt":
        return TiltModel(n_in, n_box)
    raise ValueError(f"unknown model {name}")


@torch.no_grad()
def init_output_bias(model, rate):
    """Start every box at the average danger rate of the training data (log-odds),
    so training does not waste its first steps learning that falls are rare."""
    rate = min(max(rate, 1e-6), 1 - 1e-6)
    last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]     # the output layer
    last.bias.fill_(math.log(rate / (1 - rate)))


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
