# Shazam for Bats (Python)

Detecting and classifying bat calls in 256 kHz ultrasonic field recordings.
A Python port (NumPy, pandas, scikit-learn) of the MATLAB pipeline I built during
a summer 2026 research placement at the University of York, with a stricter
evaluation than the original.

## What it does

1. **Spectrogram**: a hand-written STFT (512-sample periodic-Hann frames, hop 64).
2. **Detection**: an adaptive energy detector. In-band (12–128 kHz) frame energy
   above mean + 2σ of each recording's own energy marks a call. Gaps under 8 ms are
   merged.
3. **Features** per call: duration, RMS, zero-crossing rate, peak frequency and
   −15 dB bandwidth.
4. **Classification**: k-NN (k = 5) predicting a rule-based frequency band
   (Low < 35 kHz, Mid 35–75 kHz, High > 75 kHz) **without** using peak frequency
   as an input.

Data: 27 recordings from Bodnant over two nights (14–15 Dec 2025), 117 s of
audio, 526 detected calls. The recordings are not included (see `data/README.md`).

## Acknowledgements

This work was funded as part of an EPSRC Engineering Masterclass research
placement at the University of York, supervised by Dr Frank Stevens
(University of York). The recordings come from the Bangor University bat call
archive.

## Results

All numbers are on held-out calls. The 95% intervals come from bootstrapping
the test set (2,000 resamples).

| Experiment | Accuracy (95% CI) | Balanced acc. | Macro F1 |
|---|---|---|---|
| A. Random 80/20, stratified (106 test calls) | 90.6% (84.0–96.2) | 82.1% | 0.84 |
| **B. Train night 1 → test unseen night 2** (170 calls) | **95.3% (91.8–98.2)** | **90.7%** | **0.89** |
| C. Majority-class baseline, same split | 85.3% (80.0–90.6) | 33.3% | 0.31 |
| D. Reverse: train night 2 → test night 1 | 83.7% (79.8–87.4) | 67.2% | 0.73 |
| E. k picked by 5-fold CV on night 1 (k = 5) | 95.3% | 90.7% | 0.89 |
| F. ZCR as the only feature | 89.4% | 76.5% | 0.75 |

![Confusion matrix, night 1 → night 2](results/figures/confusion_B_night1_to_night2.png)

**What this shows**

- B reproduces the MATLAB result exactly (95.3%), so the port is faithful.
- **The baseline matters.** Night 2 is 85% Mid-band calls, so always guessing
  "Mid" already scores 85.3%. k-NN adds about 10 points of accuracy, and the
  bigger gain shows in balanced accuracy (91% vs 33%).
- **It isn't symmetric (D).** Trained on the smaller night 2 (only 12 Low and
  13 High calls), the model drops to 84% accuracy and 67% balanced accuracy on
  night 1. With so few minority-class examples, the result depends heavily on
  which night you train on.
- **ZCR does most of the work (F).** For a tonal call, ZCR ≈ 2f/fs, so it acts as
  an indirect frequency measure (correlation with peak frequency: 0.68). Leaving
  peak frequency out of the inputs reduces the circularity but doesn't remove it.
- Picking k properly by cross-validation (E) chose k = 5, the value used in the
  original work.

## Limitations

- **The labels are a proxy.** The bands are cut from peak frequency, not
  verified species or call types, so the results show the pipeline works, not
  that real call types can be told apart this well.
- **Small, imbalanced data:** 526 calls with 401 Mid, and only 25 Low or High calls on
  night 2. The confidence intervals are several points wide.
- **One site, one recorder, two consecutive nights.** A harder test would be a
  different site or device.
- **A recorder artefact** (a tone at about 55 kHz and noise at about 110 kHz) can bias
  peak-frequency and bandwidth features for weak calls. A notch filter is the
  next step.
- **The detector was tuned by eye** on a few files and hasn't been checked
  against hand-labelled calls.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/convert_mat.py          # needs data/calls_with_band.mat
pytest                                 # unit tests for every module
python scripts/evaluate.py             # writes results/metrics.csv + figures
python scripts/run_detection.py        # optional: needs the raw .wav files
```

## Layout

```
src/batcalls/      spectrogram.py  detect.py  features.py  labels.py  classify.py
scripts/           convert_mat.py  run_detection.py  evaluate.py
tests/             one test file per module (synthetic tones, so no data needed)
STUDY_NOTES.md     how each step works, and interview questions with answers
matlab_reference/  the original MATLAB code, for side-by-side comparison
results/           metrics.csv and figures (generated)
```
