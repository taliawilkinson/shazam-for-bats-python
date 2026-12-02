% fig3_scatter.m - scatter plots of call features, coloured by a simple
% rule-based frequency-band grouping

load('calls.mat');

durs = [calls.duration_ms]';
rmss = [calls.rms]';
zcrs = [calls.zcr]';
peaks = [calls.peak_freq_khz]';
bws = [calls.bandwidth_khz]';

band = cell(length(peaks),1);
for i = 1:length(peaks)
    if peaks(i) < 35
        band{i} = 'Low (<35kHz)';
    elseif peaks(i) <= 75
        band{i} = 'Mid (35-75kHz)';
    else
        band{i} = 'High (>75kHz)';
    end
end

fig = figure('Position', [0 0 1500 650]);

subplot(1,2,1);
hold on
grid on
box on
groups = {'Low (<35kHz)','Mid (35-75kHz)','High (>75kHz)'};
gcolors = [0 0.447 0.741; 0.850 0.325 0.098; 0.466 0.674 0.188];
for g = 1:3
    idx = strcmp(band, groups{g});
    plot(durs(idx), peaks(idx), '.', 'MarkerSize', 16, 'Color', gcolors(g,:));
end
set(gca, 'XScale', 'log', 'FontSize', 13);
xlabel('Duration (ms)');
ylabel('Peak frequency (kHz)');
title('Peak frequency vs. duration');
legend(groups, 'Location', 'northeast');

subplot(1,2,2);
hold on
grid on
box on
for g = 1:3
    idx = strcmp(band, groups{g});
    plot(rmss(idx), zcrs(idx), '.', 'MarkerSize', 16, 'Color', gcolors(g,:));
end
set(gca, 'FontSize', 13);
xlabel('RMS amplitude');
ylabel('Zero-crossing rate');
title('ZCR vs. RMS');
legend(groups, 'Location', 'northeast');

print(fig, 'fig3_scatter.pdf', '-dpdf', '-bestfit');
disp('saved fig3_scatter.pdf')

save('calls_with_band.mat', 'calls', 'band');