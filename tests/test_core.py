import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score

from kws.bootstrap import bootstrap_samples, point_estimates
from kws.data import make_subsets, to_float, to_int16
from kws.models import KWSCNN, LinearHead, count_params
from kws.noise import mix_at_snr
from kws.train import sample_configs


@pytest.mark.parametrize("snr", [20, 10, 0])
def test_mix_hits_target_snr(snr):
    rng = np.random.default_rng(0)
    clean = rng.normal(0, 0.1, (4, 16000)).astype(np.float32)
    noise = rng.normal(0, 0.5, (4, 16000)).astype(np.float32)
    added = mix_at_snr(clean, noise, snr) - clean
    measured = 10 * np.log10((clean**2).mean(1) / (added**2).mean(1))
    np.testing.assert_allclose(measured, snr, atol=1e-3)


def test_int16_roundtrip():
    x = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)
    np.testing.assert_array_equal(to_int16(to_float(x)), x)


def test_subsets_nested_stratified_deterministic():
    labels = np.repeat(np.arange(35), 200)
    a = make_subsets(labels, [0.01, 0.1, 1.0], seed=3)
    b = make_subsets(labels, [0.01, 0.1, 1.0], seed=3)
    assert all(np.array_equal(a[f], b[f]) for f in a)
    assert set(a[0.01]) <= set(a[0.1]) <= set(a[1.0])
    assert len(a[1.0]) == len(labels)
    assert np.all(np.bincount(labels[a[0.1]]) == 20)
    assert not np.array_equal(a[0.1], make_subsets(labels, [0.1], seed=4)[0.1])


def test_sample_configs_in_range():
    cfgs = sample_configs(12, {"lr": [1e-4, 1e-2], "wd": [1e-6, 1e-2]}, seed=0)
    assert len(cfgs) == 12
    assert all(1e-4 <= c["lr"] <= 1e-2 and 1e-6 <= c["wd"] <= 1e-2 for c in cfgs)


def test_model_sizes_match_proposal():
    cnn = KWSCNN(torch.zeros(40, 1), torch.ones(40, 1))
    head = LinearHead(torch.zeros(13, 768), torch.ones(13, 768), layer="weighted")
    assert 200_000 < count_params(cnn) < 300_000
    assert count_params(head) == 768 * 35 + 35 + 13
    assert cnn(torch.randn(2, 40, 101)).shape == (2, 35)
    assert head(torch.randn(2, 13, 768)).shape == (2, 35)


def _fake_preds(rng, y, acc, seeds=5):
    P = np.tile(y, (seeds, 1))
    flip = rng.random(P.shape) > acc
    P[flip] = rng.integers(0, 35, flip.sum())
    return P


def test_point_estimates_match_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 35, 3000)
    P = _fake_preds(rng, y, 0.8)
    pe = point_estimates(y, P, 35)
    for s in range(len(P)):
        assert pe["acc"][s] == pytest.approx((P[s] == y).mean())
        assert pe["macro_f1"][s] == pytest.approx(f1_score(y, P[s], average="macro"), abs=1e-6)


def test_bootstrap_paired_difference():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 35, 3000)
    speakers = rng.integers(0, 150, 3000)
    good, bad = _fake_preds(rng, y, 0.9), _fake_preds(rng, y, 0.6)
    s = bootstrap_samples(y, speakers, {"a": good, "b": bad, "a2": good.copy()}, n_boot=500, seed=0)
    d = s["a"]["acc"] - s["b"]["acc"]
    assert np.quantile(d, 0.025) > 0.2                       # clearly better model -> CI excludes 0
    np.testing.assert_allclose(s["a"]["acc"], s["a2"]["acc"])  # identical preds -> identical resamples
    assert 0.85 < s["a"]["acc"].mean() < 0.95


def test_augment_shift_and_masks():
    from kws.augment import LogMelAugment
    torch.manual_seed(0)
    x = torch.randn(64, 40, 101)
    fill = torch.full((40, 1), 99.0)  # sentinel so masked cells are identifiable

    # shift only: each clip is its original frames moved by one integer offset in [-10, 10]
    shifted = LogMelAugment(fill, max_shift=10, n_freq_masks=0, n_time_masks=0)(x)
    assert shifted.shape == x.shape
    for b in range(len(x)):
        assert any(torch.equal(shifted[b, :, max(s, 0):101 + min(s, 0)], x[b, :, max(-s, 0):101 - max(s, 0)])
                   for s in range(-10, 11))

    # masks only: everything is either untouched or the fill value; widths respect the limits
    masked = LogMelAugment(fill, max_shift=0, freq_width=7, time_width=10)(x)
    changed = masked != x
    assert torch.all(masked[changed] == 99.0)
    assert changed.any()
    assert (changed.all(dim=2).sum(dim=1) <= 14).all()   # <= 2 freq bands x 7 bins
    assert (changed.all(dim=1).sum(dim=1) <= 20).all()   # <= 2 time spans x 10 frames

    # disabled -> identity
    assert torch.equal(LogMelAugment(fill, max_shift=0, n_freq_masks=0, n_time_masks=0)(x), x)
