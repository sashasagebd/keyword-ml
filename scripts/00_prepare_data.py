"""Metadata, int16 waveform caches, nested training subsets, fixed noisy test sets.

Outputs (in cache_dir):
  meta.csv, words.json                 path/word/label/speaker/split for every clip
  wav_{train,val,test_clean}.npy       (N, 16000) int16
  wav_test_snr{20,10,0}.npy            same test clips with background noise mixed in
  noise_plan.csv                       which noise file + offset each test clip got
  subsets.npz                          nested stratified indices per (seed, fraction)
"""
import json

import numpy as np

from kws.config import cli
from kws.data import (SPLITS, build_metadata, load_waveforms, make_subsets, split_meta,
                      subsets_key, wav_path)
from kws.noise import load_noises, make_noise_plan, make_noisy_set

cfg, _ = cli(__doc__)
root, cache = cfg["paths"]["data_root"], cfg["paths"]["cache_dir"]
cache.mkdir(parents=True, exist_ok=True)

meta, words = build_metadata(root)
assert len(words) == 35, f"expected 35 words, found {len(words)}: {words}"
meta.to_csv(cache / "meta.csv", index=False)
(cache / "words.json").write_text(json.dumps(words))
print(meta.groupby("split").agg(clips=("path", "size"), speakers=("speaker", "nunique")))
for a, b in [("training", "validation"), ("training", "testing"), ("validation", "testing")]:
    shared = set(split_meta(meta, a).speaker) & set(split_meta(meta, b).speaker)
    print(f"speakers shared {a}/{b}: {len(shared)}")

for split, name in SPLITS.items():
    if not wav_path(cfg, name).exists():
        np.save(wav_path(cfg, name), load_waveforms(root, split_meta(meta, split).path))

labels = split_meta(meta, "training").label.to_numpy()
subsets = {}
for seed in [cfg["tune_seed"], *cfg["seeds"]]:
    for f, idx in make_subsets(labels, cfg["fractions"], seed).items():
        subsets[subsets_key(seed, f)] = idx
np.savez(cache / "subsets.npz", **subsets)
print({f: len(subsets[subsets_key(cfg["seeds"][0], f)]) for f in cfg["fractions"]}, "training clips per fraction")

test = np.load(wav_path(cfg, "test_clean"))
noises = load_noises(root)
plan = make_noise_plan(len(test), noises, cfg["noise_seed"])
plan.to_csv(cache / "noise_plan.csv", index=False)
for snr in cfg["snrs_db"]:
    out = wav_path(cfg, f"test_snr{snr}")
    if not out.exists():
        np.save(out, make_noisy_set(test, noises, plan, snr))
print("done:", sorted(p.name for p in cache.glob("*")))
