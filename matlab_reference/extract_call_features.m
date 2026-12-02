function feat = extract_call_features(seg_samples, fs, fmin, fmax)
x = seg_samples(:);
N = length(x);
feat.duration_ms = 1000 * N / fs;
feat.rms = rms(x);
feat.zcr = zcr(x);

Nfft = max(256, 2^nextpow2(N));
X = abs(fft(x, Nfft));
X = X(1:Nfft/2);
f = (0:Nfft/2-1)' * fs / Nfft;

band = (f >= fmin) & (f <= fmax);
Xb = X(band);
fb = f(band);

if isempty(Xb) || max(Xb) == 0
    feat.peak_freq_khz = 0;
    feat.bandwidth_khz = 0;
    return
end

X_db = 20*log10(Xb / max(Xb) + 1e-12);
[~, peak_idx] = max(Xb);
feat.peak_freq_khz = fb(peak_idx) / 1000;

above = X_db > -15;
idxs = find(above);
if ~isempty(idxs)
    feat.bandwidth_khz = (fb(idxs(end)) - fb(idxs(1))) / 1000;
else
    feat.bandwidth_khz = 0;
end
end