% run_all_detection.m
% Detects calls and extracts features across all recordings in the
% Bodnant dataset.

data_dir = 'Bodnant';
files = dir(fullfile(data_dir, '*.wav'));
files = {files.name};
files = sort(files);

frame_size = 512;
hop_size = 64;
fmin = 12000; fmax = 128000;

calls = struct('file', {}, 'call_idx', {}, 'start_s', {}, 'end_s', {}, ...
    'duration_ms', {}, 'rms', {}, 'zcr', {}, ...
    'peak_freq_khz', {}, 'bandwidth_khz', {}, 'date', {});

call_counter = 0;
for fi = 1:length(files)
    fname = files{fi};
    [x, fs] = audioread(fullfile(data_dir, fname));

    [S_db, f, t] = compute_spectrogram_db(x, fs, frame_size, hop_size);
    segs = detect_calls(S_db, f, t, fmin, fmax, 2.0, 0.008, 0.001);

    parts = strsplit(fname, '_');
    date_str = parts{4};

    for si = 1:size(segs,1)
        s_samp = max(1, round(segs(si,1)*fs) - round(0.0015*fs));
        e_samp = min(length(x), round(segs(si,2)*fs) + round(0.0015*fs));
        seg_x = x(s_samp:e_samp);
        if length(seg_x) < 20
            continue
        end
        feat = extract_call_features(seg_x, fs, fmin, fmax);

        call_counter = call_counter + 1;
        calls(call_counter).file = fname;
        calls(call_counter).call_idx = si;
        calls(call_counter).start_s = segs(si,1);
        calls(call_counter).end_s = segs(si,2);
        calls(call_counter).duration_ms = feat.duration_ms;
        calls(call_counter).rms = feat.rms;
        calls(call_counter).zcr = feat.zcr;
        calls(call_counter).peak_freq_khz = feat.peak_freq_khz;
        calls(call_counter).bandwidth_khz = feat.bandwidth_khz;
        calls(call_counter).date = date_str;
    end
    fprintf('%s: %d calls\n', fname, size(segs,1));
end

fprintf('\nTotal calls detected: %d\n', length(calls));
save('calls.mat', 'calls');