# keyword-ml

**Question:** For spoken keyword recognition, does a large frozen pretrained speech model
(wav2vec2-base plus a linear head) beat a CNN trained from scratch? How does the answer
change with the amount of training data (1%, 10%, 100%) and with background noise in the
test set (clean, 20, 10 and 0 dB SNR)?

Data: Google Speech Commands v0.02 (35 words, 105,829 clips, CC BY 4.0; Warden, 2018,
arXiv:1804.03209). It uses the official training/validation/test lists
(`validation_list.txt`, `testing_list.txt`). The dataset assigns each speaker to one split;
the code does not enforce this, but `00_prepare_data.py` prints the overlap, and the copy
used here has 0 shared speakers (2,112 / 256 / 250 speakers).

[Slideshow](https://docs.google.com/presentation/d/1upEwop2Ws6nWEblMP_vlABfKQ_W3zseuyTJcsvNLm8A/edit?usp=sharing)

## Results
Test accuracy, mean of 5 seeds. The difference is wav2vec2 + head minus CNN, in percentage
points, with a 95% paired bootstrap CI (test speakers × seeds, 10,000 resamples).

| training data | wav2vec2 + head | CNN (augmented) | difference, clean | difference, 0 dB SNR |
|---|---|---|---|---|
| 1% | 87.5% | 73.1% | +14.5 [+12.7, +16.2] | +17.2 [+15.0, +19.3] |
| 10% | 92.9% | 93.0% | −0.1 [−0.7, +0.5] | +0.7 [−4.5, +5.2] |
| 100% | 94.7% | 96.2% | −1.5 [−2.1, −1.0] | −13.3 [−16.1, −10.6] |

The pretrained model wins when labels are scarce, the two tie at 10%, and the CNN wins with
the full training set, by a wide margin under heavy noise. Augmentation matters for the
baseline: it adds +9.1 points [+8.1, +10.0] to the CNN at 1% and +3.3 [+2.7, +3.9] at 10%,
and without it wav2vec2 would also win at 10%. The MFCC logistic-regression floor reaches
18–29%. All tables, figures and the error analysis are written to `runs/analysis/`.

## Quick start
Needs about 2.3 GB for the download and 8 GB for `cache/`, internet access (dataset and the
wav2vec2 model), and about 3 h on the GPU. Details for each step are under
[Reproducing the results](#reproducing-the-results).
```bash
# environments (see Setup)
py -3.14 -m venv .venv && source .venv/Scripts/activate && pip install -r requirements.txt && pip install --no-deps -e . && deactivate
py -3.12 -m venv .venv-rocm && source .venv-rocm/Scripts/activate && pip install --no-cache-dir -r requirements-gpu.txt && pip install --no-deps -e . && deactivate

# data and logistic regression (CPU environment)
source .venv/Scripts/activate
python scripts/download_data.py
python scripts/00_prepare_data.py
python scripts/01_logreg.py
deactivate

# CNN, wav2vec2 and the ablation (GPU environment)
source .venv-rocm/Scripts/activate
python scripts/02_cnn.py
python scripts/03_extract_w2v2.py
python scripts/04_w2v2_head.py
python scripts/02_cnn.py --config configs/default.yaml --config configs/ablation_noaug.yaml
deactivate

# analysis (CPU environment)
source .venv/Scripts/activate
python scripts/05_analyze.py
python scripts/06_tables.py
python scripts/07_error_analysis.py
python scripts/08_ablation.py
```
Then open `runs/analysis/tables.html`, `errors.html` and `ablation.html` in a browser. To
move a table into Google Docs or Word, select the page (Ctrl+A), copy and paste; the tables
keep their formatting. If `runs/` already exists, only the analysis block is needed to
regenerate everything in `runs/analysis/`.

## Models
| model | input | trainable params |
|---|---|---|
| `logreg` (floor) | 40 MFCCs averaged over time | 1,435 (40 × 35 + 35) |
| `cnn` (strong baseline) | 40×101 log-mel | 245,123 |
| `w2v2_head` (proposed) | frozen wav2vec2-base (94.4M params), mean-pooled over time, all 13 hidden states | 26,928 (768 × 35 + 35, plus 13 layer weights) |

## Protocol
- **Training subsets:** stratified by word and nested (1% ⊂ 10% ⊂ 100%). Seed *s* uses
  subset *s* for every model, so comparisons are paired.
- **Tuning:** 12 log-uniform random-search trials per model per training size (learning
  rate and weight decay; `C` for logreg). Selection is by validation macro-F1 on the full
  validation split, using a separate tuning seed and subset (`tune_seed`).
- **Augmentation (CNN only):** random ±100 ms time shift of the log-mel frames (vacated
  frames get the clip's per-bin minimum) plus SpecAugment-style masking (2 masks of up to
  7 mel bins, 2 masks of up to 10 frames; no time warping), on training batches only. The
  settings are fixed, not tuned. The wav2vec2 head gets none because its embeddings are
  cached, so this asymmetry favours the baseline.
- **Ablation:** the CNN is also trained without augmentation at 1% and 10%, with the same
  12 hyperparameter settings, seeds and subsets (`configs/ablation_noaug.yaml`).
- **Final runs:** 5 seeds per model per size. Every epoch is run and the epoch with the best
  validation macro-F1 is kept (no early stopping).
- **Noise:** each test clip gets a fixed noise file and offset from the dataset's
  `_background_noise_` folder (6 files). The noise is scaled so the ratio of mean-square
  power over the whole 1 s clip hits the target SNR. The same segment is used at every SNR,
  and every model sees identical noisy audio. No model sees noise during training.
- **Metrics:** accuracy and macro-F1, reported as mean ± std over seeds plus a 95% bootstrap CI.
- **Bootstrap:** 10,000 resamples. Each resample draws test *speakers* and *seeds* with
  replacement, and the same draw is applied to every model. The output is per-model CIs
  and a paired CI on each difference (wav2vec2 − CNN, CNN − logreg; and for the ablation,
  CNN − CNN without augmentation, wav2vec2 − CNN without augmentation).

## Environments
All reported results were produced on one Windows 11 PC with an AMD Radeon RX 9060 XT
(16 GB), an Intel Core i9-9900K and 32 GB RAM, using two Python environments:

| environment | versions | used for |
|---|---|---|
| **CPU** (`.venv`) | Python 3.14.3, PyTorch 2.15.0 (CPU), torchaudio 2.11.1, scikit-learn 1.9.1, NumPy 2.5.5 | data download and preparation, MFCC features, logistic regression, analysis |
| **GPU** (`.venv-rocm`) | Python 3.12.10, PyTorch 2.9.1 with ROCm 7.2.1 (AMD's Windows build), torchaudio 2.9.1, transformers 5.23.0, scikit-learn 1.9.1, NumPy 2.5.5 | wav2vec2 embeddings, wav2vec2 head, CNN (main run and ablation) |

Exact versions of every direct dependency are pinned in `requirements.txt` (CPU) and
`requirements-gpu.txt` (GPU). Transitive dependencies are not pinned.

The AMD graphics driver used was version 32.0.32029.2010 (as reported by Windows). Older
drivers were not tested; see AMD's ROCm release notes for the supported versions.

### Setup (Git Bash on Windows; run from the repository root)
CPU environment:
```bash
py -3.14 -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
pip install --no-deps -e .
pytest                                   # 10 tests
deactivate
```
GPU environment (AMD GPU, Windows, Python 3.12 only):
```bash
py -3.12 -m venv .venv-rocm
source .venv-rocm/Scripts/activate
pip install --no-cache-dir -r requirements-gpu.txt
pip install --no-deps -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.9.1+rocm7.2.1 True
deactivate
```
`--no-deps` keeps pip from replacing the pinned PyTorch build when installing the package.
On an NVIDIA GPU, install a CUDA build of PyTorch instead; the ROCm workarounds below do
nothing there. Results on other hardware were not tested.

## Reproducing the results
Every script takes `--config FILE` (repeatable; later files override earlier ones) and
uses `configs/default.yaml` when none is given. `02_cnn.py` and `04_w2v2_head.py` also take
`--stage tune|final|all` (default `all`). Activate the environment named in each step.

| # | env | command | config | writes |
|---|---|---|---|---|
| 1 | CPU | `python scripts/download_data.py` | default.yaml (`paths.data_root`) | `data/SpeechCommands/speech_commands_v0.02/`; also a temporary archive, `data/SpeechCommands/speech_commands_v0.02.tar.gz`, deleted after extraction unless `--keep-archive` is passed |
| 2 | CPU | `python scripts/00_prepare_data.py` | default.yaml | `cache/meta.csv`, `words.json`, `subsets.npz`, `noise_plan.csv`, `wav_{train,val,test_clean}.npy`, `wav_test_snr{20,10,0}.npy` |
| 3 | CPU | `python scripts/01_logreg.py` | default.yaml | `cache/features/mfcc_*.npy`, `runs/logreg/` |
| 4 | GPU | `python scripts/02_cnn.py` | default.yaml | `cache/features/logmel_*.npy` (if absent), `runs/cnn/` |
| 5 | GPU | `python scripts/03_extract_w2v2.py` | default.yaml | `cache/features/w2v2_*.npy`, shape (N, 13, 768) |
| 6 | GPU | `python scripts/04_w2v2_head.py` | default.yaml | `runs/w2v2_head/` |
| 7 | GPU | `python scripts/02_cnn.py --config configs/default.yaml --config configs/ablation_noaug.yaml` | default.yaml + ablation_noaug.yaml | `runs/cnn_noaug/` |
| 8 | CPU | `python scripts/05_analyze.py` | default.yaml | `runs/analysis/summary.csv`, `differences.csv`, `acc_vs_data.png`, `acc_vs_snr.png`, `acc_vs_snr_{1,10,100}pct.png` |
| 9 | CPU | `python scripts/06_tables.py` | default.yaml | `runs/analysis/tables.html` |
| 10 | CPU | `python scripts/07_error_analysis.py` | default.yaml | `runs/analysis/per_word_f1.csv`, `top_confusions.csv`, `confusion_{cnn,w2v2_head}_{1,10,100}pct_snr0.png`, `errors.html` |
| 11 | CPU | `python scripts/08_ablation.py` | default.yaml | `runs/analysis/ablation.csv`, `ablation.html` |

Dependencies between steps: 3, 4 and 5 need step 2; 6 needs 5; 7 needs 2; 8 needs 3, 4 and
6; 9 needs 8; 10 needs 4 and 6; 11 needs 4, 6, 7 and 8 (or 10), since `08_ablation.py` writes
into `runs/analysis/`, which only `05_analyze.py` and `07_error_analysis.py` create. In step 7, `default.yaml` must come
first: `ablation_noaug.yaml` only overrides `fractions`, `cnn.run_name` and
`cnn.augment.enabled`. Step 5 downloads `facebook/wav2vec2-base` from Hugging Face on
first use.

`02_cnn.py` computes log-mels on whatever device it runs on if `cache/features/logmel_*.npy`
does not exist yet. For the reported results they were computed on the CPU (by a smoke
test, below), so a fresh GPU run can differ in the last digits.

**Noise evaluation** is not a separate step. Step 2 builds the three noisy test sets once.
Steps 3, 4, 6 and 7 evaluate every final model on the clean and all three noisy test sets
and save per-clip predictions (`preds_{clean,snr20,snr10,snr0}.npy`), which steps 8, 10 and
11 read.

**Smoke test** (optional, minutes; writes results to `runs_smoke/`, and log-mel caches to
`cache/features/` if they are missing, because `smoke.yaml` overrides only `runs_dir`):
```bash
python scripts/02_cnn.py --config configs/default.yaml --config configs/smoke.yaml
```

### Resuming
Interrupted runs can be restarted with the same command:
- Tuning resumes at the first unfinished trial; finished trials are read back from
  `runs/<model>/tuning.json` (`src/kws/train.py`, `run_tuning`).
- A final run is skipped if its `done.json` exists (`run_final`).
- `00_prepare_data.py` skips waveform and noisy-set files that exist (it always rewrites
  `meta.csv`, `subsets.npz` and `noise_plan.csv`, which are deterministic).
- `01_logreg.py`, `02_cnn.py` and `03_extract_w2v2.py` skip feature files that exist.

The trial or run that was in progress when a script stopped is lost and is rerun. Resuming
assumes the config has not changed. The analysis scripts (05–08) always recompute
everything.

## Seeds and determinism
`configs/default.yaml` sets `seeds: [0, 1, 2, 3, 4]` (final runs) and `tune_seed: 999`
(tuning subset and initialisation). The trial settings at each size are drawn with seed
`tune_seed × 100 + position of the size in fractions`, so the ablation tries the same 12
settings as the main CNN. `noise_seed: 1234` fixes the noise plan and `bootstrap.seed: 0`
fixes the bootstrap resamples. `set_seed` in `src/kws/train.py` seeds Python, NumPy and
PyTorch before every trial and run, and batch order uses its own seeded generator.

Deterministic GPU algorithms are not enabled (no `torch.use_deterministic_algorithms` or
`cudnn.deterministic`), so GPU runs are seeded but not guaranteed to reproduce bit for bit.

## ROCm workarounds (AMD GPU on Windows)
Two problems with ROCm 7.2.1 on Windows were worked around in code. Both do nothing on CUDA
or CPU.
- **Batch norm.** MIOpen could not compile its batch-norm training kernel for this GPU
  (gfx1200), and training hung. `BatchNorm2d` in `src/kws/models.py` disables MIOpen for
  batch norm only, so batch norm uses PyTorch's built-in kernel while convolutions still use
  MIOpen. The two kernels compute the same operation; results are not claimed to be
  bit-identical. See the class docstring.
- **Shutdown hang.** After heavy GPU use the Python process could hang at exit. `finish()`
  in `src/kws/config.py` is called at the end of `02_cnn.py`, `03_extract_w2v2.py` and
  `04_w2v2_head.py`; on ROCm it exits immediately after every result file has been written.
  See its docstring.

## Outputs
| path | contents |
|---|---|
| `cache/` | waveform caches, subsets, noise plan, features (7.8 GB) |
| `runs/<model>/tuning.json` | every tuning trial and the chosen hyperparameters (`logreg`, `cnn`, `w2v2_head`, `cnn_noaug`) |
| `runs/<model>/frac<f>/seed<s>/` | `done.json` (validation and test metrics), `preds_*.npy`, `model.pt` (not logreg), `layer_weights.json` (w2v2_head only) |
| `runs/cnn_noaug/` | the no-augmentation ablation, 1% and 10% only |
| `runs/analysis/` | `summary.csv`, `differences.csv`, `tables.html`, `acc_vs_data.png`, `acc_vs_snr.png`, `acc_vs_snr_{1,10,100}pct.png`, `per_word_f1.csv`, `top_confusions.csv`, `confusion_{cnn,w2v2_head}_{1,10,100}pct_snr0.png`, `errors.html`, `ablation.csv`, `ablation.html` |

**Git:** `.gitignore` excludes `data/`, `cache/`, `runs/`, `runs_smoke/` and both virtual
environments, so no dataset, cache or result file is committed; the repository holds code,
configs and docs only. No file outside those ignored folders exceeds 50 MB (the largest is
under 10 KB). Inside them, `cache/` holds 18 files over 50 MB, up to 2.7 GB
(`cache/wav_train.npy`); `runs/` is 34 MB in total, and its largest files are the ~1 MB
`model.pt` checkpoints.

## Compute (actual times, RX 9060 XT)
| step | time |
|---|---|
| wav2vec2 embeddings (all 6 splits) | 5.5 min |
| wav2vec2 head: tuning (36 trials) | 15 min |
| wav2vec2 head: final runs (15) | 5 min |
| CNN: tuning (36 trials) | 1 h 30 min |
| CNN: final runs (15) | 45 min |
| CNN ablation, no augmentation: tuning (24 trials) | 30 min* |
| CNN ablation, no augmentation: final runs (10) | 15 min* |
| Logistic regression: tuning + final runs (CPU, MFCCs already cached) | under 1 min* |

\* From file timestamps rather than the timing log.

Test-set evaluation (including the noisy test sets) happens inside each final run and was
not timed separately. Data preparation was not timed. The analysis scripts run on the CPU in
a few minutes or less: 05 and 08 take longest because of the 10,000-resample bootstrap.

## Layout
```
configs/   default.yaml (all settings) · ablation_noaug.yaml · smoke.yaml (tiny check)
src/kws/   data · noise · features · augment · embed · models · train · evaluate · bootstrap · config
scripts/   download_data → 00_prepare_data → 01_logreg → 02_cnn → 03_extract_w2v2 → 04_w2v2_head
           → 05_analyze → 06_tables → 07_error_analysis → 08_ablation
tests/     pytest: SNR math, subset nesting, model sizes, augmentation, bootstrap vs sklearn
```

## Citation
Warden, P. (2018). Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition.
arXiv:1804.03209.
