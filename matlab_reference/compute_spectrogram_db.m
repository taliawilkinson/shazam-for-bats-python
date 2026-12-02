function [S_db, f, t] = compute_spectrogram_db(x, fs, frame_size, hop_size)
x = x(:);
N = length(x);
step_size = hop_size;
Nframes = floor((N - frame_size) / step_size) + 1;

win = hann(frame_size, 'periodic');
S_db = zeros(frame_size/2, Nframes);

for k = 1:Nframes
    start_idx = (k-1)*step_size + 1;
    frame = x(start_idx : start_idx + frame_size - 1);
    frame = frame .* win;
    X = fft(frame);
    mag = abs(X(1:frame_size/2));
    S_db(:,k) = 20*log10(mag + 1e-12);
end

f = (0:frame_size/2-1)' * fs / frame_size;
t = ((0:Nframes-1) * step_size + frame_size/2) / fs;
end