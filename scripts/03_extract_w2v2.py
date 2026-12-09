"""Run frozen wav2vec2-base once over every clip (train, val, clean + noisy test)
and cache time-averaged hidden states from all 13 layers as (N, 13, 768) float16.

~105K clean clips + ~33K noisy test clips. Resumable per split. Needs a GPU in practice.
"""
import numpy as np

from kws.config import cli, conditions, finish, get_device
from kws.data import load_wavs
from kws.embed import extract_layer_means, load_wav2vec2

cfg, _ = cli(__doc__)
device = get_device(cfg)
mcfg = cfg["w2v2_head"]
feat_dir = cfg["paths"]["cache_dir"] / "features"
feat_dir.mkdir(parents=True, exist_ok=True)

model = load_wav2vec2(mcfg["model_name"], device)
print(f"wav2vec2 parameters (frozen): {sum(p.numel() for p in model.parameters()):,} on {device}")
for name in ["train", "val", *[f"test_{c}" for c in conditions(cfg)]]:
    out = feat_dir / f"w2v2_{name}.npy"
    if out.exists():
        print("skip", out.name)
        continue
    emb = extract_layer_means(model, load_wavs(cfg, name), device, batch=mcfg["extract_batch_size"])
    np.save(out, emb)
    print("saved", out.name, emb.shape)

finish()  # see kws.config.finish: avoids a ROCm-on-Windows hang at interpreter exit
