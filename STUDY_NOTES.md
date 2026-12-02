# Study notes

Read this before any interview where the project might come up. It takes about 45 minutes.
The analysis (detector design, features, k-NN, unseen-night test, artefact
finding) is your placement work. The Python port and the extra experiments
C–F were written with AI help. If asked, say so plainly ("I ported it to Python
with an AI assistant, then stress-tested my original result"). Interviewers
care far more that you understand the numbers than who typed the code.

---

## 1. The pipeline in one minute

> "27 ultrasonic recordings at 256 kHz from Bodnant over two nights. I computed
> a spectrogram, summed the energy in the 12–128 kHz bat band per frame, and
> flagged frames above the recording's own mean + 2 standard deviations as calls.
> That gave 526 calls. For each I measured duration, RMS, zero-crossing rate, peak
> frequency and bandwidth. There were no species labels, so I made a proxy label,
> Low, Mid or High frequency band, and trained a k-NN on the other four
> features to predict it. Trained on night 1 and tested on unseen night 2,
> it gets 95%. But the majority-class baseline is 85%, so the real lift is about
> 10 points, and most of the signal comes from the zero-crossing rate."

## 2. Each step, and what to know

### Spectrogram (`spectrogram.py`)
- 512-sample frames (2 ms at 256 kHz), hop 64, periodic Hann window, FFT, keep
  the 256 positive-frequency bins, convert to dB.
- **Frequency resolution** = fs / N = 256,000 / 512 = **500 Hz per bin**. **Time
  resolution** is about 2 ms. Doubling N halves the bin width but blurs timing. That's
  the time–frequency trade-off.
- **Why a window?** Cutting a frame out of a signal creates sharp edges, which
  leak energy into other bins (spectral leakage). Hann tapers the edges.
- **Periodic vs symmetric Hann:** the periodic window is built over N+1 points
  with the last one dropped. It's the right choice for FFT analysis.
- The Python version is **vectorised**: all frames go into one 2-D array and one
  FFT call, instead of MATLAB's per-frame loop. That's much faster.

### Detector (`detect.py`)
- Energy per frame: E = 10·log10(Σ|X|² over 12–128 kHz).
- **Adaptive threshold** θ = mean(E) + 2·std(E), computed per recording. That
  matters because background noise varies between recordings, so a fixed dB level
  would over-detect in noisy files and miss calls in quiet ones.
- Weakness: in a recording that's almost all calls, the mean is high, so some
  calls fall below θ.
- Gaps under 8 ms are merged, and segments under 1 ms are dropped.
- Porting trap: MATLAB `std` divides by N−1, while NumPy divides by N unless you pass `ddof=1`.

### Features (`features.py`)
- **Duration, RMS** (loudness, which also depends on distance to the bat), **ZCR**,
  **peak frequency** (FFT argmax in band), and **bandwidth** (span within 15 dB of the peak).
- **ZCR ≈ 2f / fs for a pure tone**, because a sine crosses zero twice per cycle.
  So ZCR is an indirect frequency measure. That matters in Section 4.

### Labels (`labels.py`)
- Low < 35 kHz ≤ Mid ≤ 75 kHz < High, all based on peak frequency.
- This is a **proxy**, not ground truth. No species or call-type labels existed.

### Classifier (`classify.py`)
- MinMax scaling → k-NN, k = 5, Euclidean distance.
- **Why scale?** k-NN uses distances. Unscaled, duration (tens of ms) would swamp
  ZCR (0 to 1).
- **Why a Pipeline?** The scaler learns min and max from the training data only. The
  MATLAB version normalised everything before splitting, which leaks a little
  information from the test set. It's the same idea as **look-ahead bias** in a backtest.
- **Why k-NN?** It's simple, has almost no assumptions, and suits a small dataset
  with few features. Drawbacks: it slows down with large datasets, it's sensitive
  to scaling and to irrelevant features, and it gives no feature importance.
  Next things to try: logistic regression (a linear baseline you can interpret) and a
  random forest (handles non-linear patterns and gives feature importances).

## 3. The numbers (memorise these)

| | Accuracy | Balanced acc. |
|---|---|---|
| Night 1 → night 2 (headline) | 95.3% (CI 92–98) | 91% |
| Always guess "Mid" | 85.3% | 33% |
| Night 2 → night 1 (reversed) | 83.7% | 67% |
| ZCR alone | 89.4% | 77% |
| Random 80/20 split | 90.6% | 82% |

Class counts: night 1 has 256 Mid, 58 High and 42 Low calls. Night 2 has 145 Mid,
13 High and 12 Low.

## 4. Likely questions, with answers

**"95% sounds high. What's the baseline?"**
85.3%, from always predicting Mid. So the lift is about 10 points of accuracy, and
balanced accuracy goes from 33% to 91%. Balanced accuracy is the better metric
here because the classes are imbalanced.

**"Isn't predicting a label made from peak frequency circular?"**
Partly. I left peak frequency out of the inputs on purpose. But ZCR tracks
frequency for tonal calls (≈ 2f/fs, correlation 0.68). ZCR alone gets 89%, so
much of the result is the model recovering frequency indirectly. The honest claim
is that the pipeline works end to end. It isn't yet evidence of real call-type
classification.

**"Why test on a different night instead of a random split?"**
Calls in the same recording are near-duplicates (bats repeat calls in a bout). A
random split puts siblings on both sides, which inflates the score. That's the same
problem as random-splitting time-series data. Holding out a whole night is closer
to real use. It's still the same site and recorder, though, so it's only a partly
independent test.

**"Is the result robust?"**
Not fully. Reversing the nights drops accuracy to 84% and balanced accuracy to 67%,
because night 2 has only 12 Low and 13 High calls to learn from. The bootstrap CI on
the headline result is 92–98%.

**"How did you choose k?"**
Originally k = 5 came from the course lab. In the Python version I chose k by
5-fold cross-validation on night 1 only, and it also picked k = 5. Night 2
was never used for tuning. Using it would make it no longer an unseen test.

**"Tell me about the recorder artefact."**
Every spectrogram showed a steady tone at about 55 kHz and noise at about 110 kHz,
even in silence. An FFT of a 2 s quiet section confirmed it. The tone doesn't change
over time, unlike a real bat call sweep, so it's electronic. It can pull peak-frequency
readings for weak calls. The fix would be a notch filter before feature extraction.

**"How does this relate to quant work?"**
It's the same discipline as checking a trading signal: always compare against a
benchmark (the majority baseline), test out-of-sample in a separate time period (the
unseen night), avoid look-ahead (fit the scaler on training data only), and
admit when an apparent edge is really a known factor in disguise (ZCR ≈ frequency).

**"What would you do next?"**
Get real call-type labels from Bangor, add a notch filter, validate the detector
against hand-labelled calls, try logistic regression or a random forest, and
test on a different site.

## 5. Things you should be able to do live
- Draw the pipeline as five boxes.
- Explain fs/N and the time–frequency trade-off.
- Explain why ZCR ≈ 2f/fs.
- Explain baseline vs accuracy vs balanced accuracy on a whiteboard.
- Explain data leakage with the scaler example.
