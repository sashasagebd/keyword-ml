"""Frozen wav2vec2-base embeddings: time-averaged hidden states from all 13 layers.

Caching every layer (CNN feature projection output + 12 transformer layers) costs
~2 GB in fp16 and lets the head pick a layer (or learn a mix) with no extra GPU time.
"""
from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm


def load_wav2vec2(model_name: str, device):
    from transformers import Wav2Vec2Model

    model = Wav2Vec2Model.from_pretrained(model_name).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def extract_layer_means(model, wavs_int16: np.ndarray, device, batch: int = 64) -> np.ndarray:
    """(N, 16000) int16 -> (N, 13, 768) float16."""
    outs = []
    use_amp = device.type == "cuda"
    for i in tqdm(range(0, len(wavs_int16), batch), desc="wav2vec2", mininterval=10):
        x = torch.from_numpy(np.asarray(wavs_int16[i : i + batch]).astype(np.float32) / 32768.0).to(device)
        x = (x - x.mean(dim=1, keepdim=True)) / torch.sqrt(x.var(dim=1, keepdim=True) + 1e-7)  # HF do_normalize
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            hs = model(x, output_hidden_states=True).hidden_states  # 13 x (B, T, 768)
        outs.append(torch.stack([h.float().mean(dim=1) for h in hs], dim=1).half().cpu().numpy())
    return np.concatenate(outs)
