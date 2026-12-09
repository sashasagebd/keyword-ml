"""Hand-crafted features: log-mel spectrograms (CNN) and mean MFCCs (logistic regression)."""
from __future__ import annotations

import numpy as np
import torch
import torchaudio

from .data import SAMPLE_RATE

N_MELS = 40
MEL_KW = dict(n_fft=480, win_length=480, hop_length=160, n_mels=N_MELS)  # 30 ms window, 10 ms hop


def _batched(fn, wavs_int16: np.ndarray, device, batch: int) -> np.ndarray:
    outs = []
    for i in range(0, len(wavs_int16), batch):
        x = torch.from_numpy(np.asarray(wavs_int16[i : i + batch]).astype(np.float32) / 32768.0).to(device)
        outs.append(fn(x).cpu().numpy())
    return np.concatenate(outs)


@torch.no_grad()
def compute_logmel(wavs_int16: np.ndarray, device, batch: int = 1024) -> np.ndarray:
    """(N, 16000) int16 -> (N, 40, 101) float16 log-mel."""
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SAMPLE_RATE, **MEL_KW).to(device)
    return _batched(lambda x: torch.log(mel(x) + 1e-6).half(), wavs_int16, device, batch)


@torch.no_grad()
def compute_mfcc_mean(wavs_int16: np.ndarray, device, n_mfcc: int = 40, batch: int = 1024) -> np.ndarray:
    """(N, 16000) int16 -> (N, n_mfcc) float32, MFCCs averaged over time."""
    mfcc = torchaudio.transforms.MFCC(sample_rate=SAMPLE_RATE, n_mfcc=n_mfcc, melkwargs=MEL_KW).to(device)
    return _batched(lambda x: mfcc(x).mean(dim=-1), wavs_int16, device, batch)
