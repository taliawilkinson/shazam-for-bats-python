% fig2_artifact_check.m - FFT magnitude spectrum of a quiet, call-free
% section, to check for persistent tonal artefacts.

[x, fs] = audioread(fullfile('Bodnant', 'Bodnant_Interior_2MU02646B2_20251214_175517.wav'));
x_start = round(10*fs);
N = round(2*fs);
seg = x(x_start : x_start+N-1);

X = abs(fft(seg));
X = X(1:N/2);
f = (0:N/2-1)' * fs / N;

X_REF = max(X);
L = 20*log10(X / X_REF + 1e-12);

fig = figure;
plot(f/1000, L, 'LineWidth', 0.6);
xlabel('Frequency (kHz)');
ylabel('Level (dB)');
title('FFT magnitude spectrum of a quiet (non-call) 2 s section');
xlim([0 fs/2000]);   % trim to Nyquist (128 kHz) - no empty area beyond data
ylim([-140 0]);       % cap top of y-axis at 0 dB (reference level)
hold on
xline_y = ylim();
plot([55 55], xline_y, 'r--');
plot([110 110], xline_y, 'Color', [1 0.5 0], 'LineStyle', '--');
legend('Spectrum', '55 kHz', '110 kHz', 'Location', 'southoutside', 'Orientation', 'horizontal');
grid on
print(fig, 'fig2_artifact_check.pdf', '-dpdf', '-bestfit');
disp('saved fig2_artifact_check.pdf')