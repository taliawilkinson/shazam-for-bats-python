% repeated_segments.m - find each call's nearest match by simple
% Euclidean distance in normalised feature space

load('calls_with_band.mat');

n = length(calls);
F = [ [calls.duration_ms]', [calls.rms]', [calls.zcr]', ...
    [calls.peak_freq_khz]', [calls.bandwidth_khz]' ];

Fn = normalize(F, 'range');

nearest_idx = zeros(n,1);
nearest_dist = zeros(n,1);
for i = 1:n
    best_d = inf;
    best_j = -1;
    for j = 1:n
        if j == i
            continue
        end
        d = sqrt(sum((Fn(i,:) - Fn(j,:)).^2));
        if d < best_d
            best_d = d;
            best_j = j;
        end
    end
    nearest_idx(i) = best_j;
    nearest_dist(i) = best_d;
end

cross_file_count = 0;
for i = 1:n
    if ~strcmp(calls(i).file, calls(nearest_idx(i)).file)
        cross_file_count = cross_file_count + 1;
    end
end

fprintf('Total calls: %d\n', n);
fprintf('Calls whose nearest match is in a DIFFERENT recording: %d (%.1f%%)\n', ...
    cross_file_count, 100*cross_file_count/n);

save('similarity_results.mat', 'nearest_idx', 'nearest_dist', ...
    'cross_file_count', 'n', 'Fn');