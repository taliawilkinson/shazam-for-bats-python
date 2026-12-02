function segments = detect_calls(S_db, f, t, fmin, fmax, k_std, min_gap_s, min_dur_s)
band = (f >= fmin) & (f <= fmax);
mag_lin = 10.^(S_db(band,:)/20);
frame_energy = sum(mag_lin.^2, 1);
energy_db = 10*log10(frame_energy + 1e-12);

thresh = mean(energy_db) + k_std*std(energy_db);
active = energy_db > thresh;

segments = [];
in_seg = false;
for i = 1:length(active)
    if active(i) && ~in_seg
        seg_start = t(i);
        in_seg = true;
    elseif ~active(i) && in_seg
        seg_end = t(i);
        segments = [segments; seg_start seg_end];
        in_seg = false;
    end
end
if in_seg
    segments = [segments; seg_start t(end)];
end

if isempty(segments)
    return
end

merged = segments(1,:);
for i = 2:size(segments,1)
    if segments(i,1) - merged(end,2) < min_gap_s
        merged(end,2) = segments(i,2);
    else
        merged = [merged; segments(i,:)];
    end
end

durs = merged(:,2) - merged(:,1);
merged = merged(durs >= min_dur_s, :);
segments = merged;
end