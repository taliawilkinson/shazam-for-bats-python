% fig1_overview.m - waveform + spectrogram for four representative recordings

data_dir = 'Bodnant';
rep_files = { ...
    'Bodnant_Interior_2MU02646B2_20251214_172711.wav', ...
    'Bodnant_Interior_2MU02646B2_20251214_175517.wav', ...
    'Bodnant_Interior_2MU02646B2_20251215_203334.wav', ...
    'Bodnant_Interior_2MU02646B2_20251215_214850.wav' };
labels = {'(a)','(b)','(c)','(d)'};

fig = figure('Position', [0 0 1500 1500]);

for i = 1:4
    [x, fs] = audioread(fullfile(data_dir, rep_files{i}));
    tvec = (0:length(x)-1)/fs;

    subplot(4,2,(i-1)*2+1);
    plot(tvec, x, 'LineWidth', 0.5);
    grid on
    ylabel('Amplitude');
    title(sprintf('%s %s (%.1f s)', labels{i}, rep_files{i}, tvec(end)), ...
        'Interpreter', 'none', 'FontSize', 10);
    if i==4, xlabel('Time (s)'); end
    set(gca, 'FontSize', 11);

    [S_db, f, t] = compute_spectrogram_db(x, fs, 512, 128);
    S_disp = S_db - max(S_db(:));

    ax = subplot(4,2,(i-1)*2+2);
    pos = get(ax, 'Position');
    imagesc(t, f/1000, S_disp, [-80 0]);
    axis xy;
    colormap(hot);
    ylabel('Freq (kHz)');
    title(sprintf('%s spectrogram', labels{i}), 'FontSize', 10);
    if i==4, xlabel('Time (s)'); end
    set(gca, 'FontSize', 11);

    if i==1
        c = colorbar;
        ylabel(c, 'Magnitude (dB)');
        % restore this axes to the same size as the other spectrograms
        % (adding a colorbar otherwise shrinks only this subplot)
        set(ax, 'Position', pos);
    end
end

print(fig, 'fig1_overview.pdf', '-dpdf', '-bestfit');
disp('saved fig1_overview.pdf')