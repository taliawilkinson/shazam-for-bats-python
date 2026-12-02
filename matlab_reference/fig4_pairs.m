% fig4_pairs.m - spectrograms of three example cross-recording matched
% call pairs

load('calls_with_band.mat');
load('similarity_results.mat');
data_dir = 'Bodnant';

n = length(calls);
cross_pairs = [];
for i = 1:n
    j = nearest_idx(i);
    if ~strcmp(calls(i).file, calls(j).file)
        cross_pairs = [cross_pairs; i j nearest_dist(i)];
    end
end
cross_pairs = sortrows(cross_pairs, 3);

chosen = [];
used_pairs = {};
for k = 1:size(cross_pairs,1)
    i = cross_pairs(k,1); j = cross_pairs(k,2);
    pi_ = calls(i).peak_freq_khz; pj_ = calls(j).peak_freq_khz;
    if (abs(pi_-55)<3 || abs(pi_-110)<3 || abs(pj_-55)<3 || abs(pj_-110)<3)
        continue
    end
    pair_key = sprintf('%d_%d', min(i,j), max(i,j));
    if any(strcmp(used_pairs, pair_key))
        continue
    end
    used_pairs{end+1} = pair_key;
    chosen = [chosen; i j cross_pairs(k,3)];
    if size(chosen,1) == 3
        break
    end
end

% explicit subplot positions (normalized figure units) with a generous
% vertical gap - big enough to hold the row above's x-axis ticks AND
% the row below's title without collision
left_margin = 0.09; colw = 0.40; hgap = 0.08;
bottom_margin = 0.10; rowh = 0.20; vgap = 0.15;

fig = figure('Position', [0 0 1300 1700]);
for row = 1:3
    i = chosen(row,1); j = chosen(row,2);
    pair_idx = [i j];
    for col = 1:2
        idx = pair_idx(col);
        [x, fs] = audioread(fullfile(data_dir, calls(idx).file));
        s_samp = max(1, round(calls(idx).start_s*fs) - round(0.001*fs));
        e_samp = min(length(x), round(calls(idx).end_s*fs) + round(0.001*fs));
        seg = x(s_samp:e_samp);

        [S_db, f, t] = compute_spectrogram_db(seg, fs, 128, 8);
        S_disp = S_db - max(S_db(:));

        xpos = left_margin + (col-1)*(colw+hgap);
        ypos = bottom_margin + (3-row)*(rowh+vgap);
        ax = subplot('Position', [xpos ypos colw rowh]);
        pos = get(ax, 'Position');
        imagesc(t*1000, f/1000, S_disp, [-60 0]);
        axis xy;
        colormap(hot);
        ylabel('Freq (kHz)');
        set(gca, 'FontSize', 11);
        if row == 3
            xlabel('Time (ms)');
        end

        [~, name_noext, ~] = fileparts(calls(idx).file);
        parts = strsplit(name_noext, '_');
        rec_id = strjoin(parts(end-1:end), '_');
        title(sprintf('Recording %s, call #%d (peak %.0f kHz)', ...
            rec_id, calls(idx).call_idx, calls(idx).peak_freq_khz), ...
            'FontSize', 10, 'Interpreter', 'none');

        if row==1 && col==2
            c = colorbar;
            ylabel(c, 'Magnitude (dB)');
            set(ax, 'Position', pos);
        end
    end
end

print(fig, 'fig4_pairs.pdf', '-dpdf', '-bestfit');
disp('saved fig4_pairs.pdf')