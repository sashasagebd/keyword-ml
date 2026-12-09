"""Training-time augmentation for the CNN's log-mel input (never applied at val/test).

Works on cached (B, 40, 101) log-mels, entirely on the batch's device:
  1. time shift: roll each clip by up to +-max_shift frames (10 ms each); the frames that
     shift in are filled with that clip's per-bin minimum (its quietest level, i.e. silence).
  2. SpecAugment (Park et al., 2019): n_freq_masks bands of up to freq_width mel bins and
     n_time_masks spans of up to time_width frames, filled with the training-set mean of
     each bin, which is exactly 0 after the model's input standardisation.
No noise is added, so no model hears background noise during training.
Randomness comes from torch's global RNG, which set_seed() fixes before every run.
"""
from __future__ import annotations

import torch


def _band_masks(batch: int, n_masks: int, max_width: int, length: int, device) -> torch.Tensor:
    """(batch, length) bool: union of n_masks random bands, each of width 0..max_width."""
    pos = torch.arange(length, device=device)
    mask = torch.zeros(batch, length, dtype=torch.bool, device=device)
    for _ in range(n_masks):
        width = torch.randint(0, max_width + 1, (batch, 1), device=device)
        start = (torch.rand(batch, 1, device=device) * (length - width + 1)).long()
        mask |= (pos >= start) & (pos < start + width)
    return mask


class LogMelAugment:
    def __init__(self, fill: torch.Tensor, max_shift: int = 10, n_freq_masks: int = 2, freq_width: int = 7,
                 n_time_masks: int = 2, time_width: int = 10):
        self.fill = fill.float()  # (n_mels, 1): per-bin training mean
        self.max_shift, self.n_freq_masks, self.freq_width = max_shift, n_freq_masks, freq_width
        self.n_time_masks, self.time_width = n_time_masks, time_width

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        B, F, T = x.shape
        dev = x.device
        if self.max_shift > 0:
            shift = torch.randint(-self.max_shift, self.max_shift + 1, (B, 1), device=dev)
            src = torch.arange(T, device=dev) - shift                       # (B, T) source frame
            valid = ((src >= 0) & (src < T)).unsqueeze(1)                    # (B, 1, T)
            gathered = x.gather(2, src.clamp(0, T - 1).unsqueeze(1).expand(B, F, T))
            x = torch.where(valid, gathered, x.amin(dim=2, keepdim=True))
        fill = self.fill.to(dev)
        if self.n_freq_masks:
            fm = _band_masks(B, self.n_freq_masks, self.freq_width, F, dev).unsqueeze(2)  # (B, F, 1)
            x = torch.where(fm, fill, x)
        if self.n_time_masks:
            tm = _band_masks(B, self.n_time_masks, self.time_width, T, dev).unsqueeze(1)  # (B, 1, T)
            x = torch.where(tm, fill, x)
        return x
