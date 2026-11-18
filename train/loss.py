"""loss.py - masked log-loss for option 3 (discrete-time survival).

For every box:  label 1 -> -ln(d)   label 0 -> -ln(1 - d)   skip (-1) -> ignored
Summed over the boxes of a row this is exactly the negative log-likelihood of the
discrete-time survival model; here it is averaged over all observed cells of the batch.
"""
import torch
import torch.nn.functional as F


def masked_bce(logits, y):
    mask = (y >= 0).float()
    target = (y == 1).float()
    cell = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (cell * mask).sum() / mask.sum().clamp(min=1.0)
