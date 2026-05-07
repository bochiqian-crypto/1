function analyze_srp_alignment()
% analyze_srp_alignment
% Diagnose SRP azimuth alignment issues against GT for LOCATA dicit task3.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));

T = load_sequence_index(fullfile(root_dir, 'data', 'index', 'sequence_index.csv'));
T = T(contains(lower(T.sequence_id), '_dicit'), :);

w = @(x) mod(x + pi, 2 * pi) - pi;
map_names = {'az', 'neg_az', 'az_plus_pi', 'neg_az_plus_pi'};
out = cell(height(T), 9);

for i = 1:height(T)
    seq_id = char(T.sequence_id(i));
    seq = load_sequence(char(T.prepared_file(i)));
    S = load(fullfile(root_dir, 'results', 'predictions', 'raw_srp', [seq_id '_raw_srp.mat']), 'result');
    az = S.result.pred.azimuth(:);
    gt = seq.gt.azimuth(:);
    m = isfinite(az) & isfinite(gt);
    az = az(m);
    gt = gt(m);

    maps = [az, -az, w(az + pi), w(-az + pi)];
    maes = nan(1, 4);
    rmses = nan(1, 4);
    corrv = nan(1, 4);
    for j = 1:4
        e = w(maps(:, j) - gt);
        maes(j) = rad2deg(mean(abs(e)));
        rmses(j) = rad2deg(sqrt(mean(e .^ 2)));
        corrv(j) = corr(cos(maps(:, j)), cos(gt), 'Rows', 'complete');
    end
    [best_mae, bidx] = min(maes);
    out{i, 1} = string(seq_id);
    out{i, 2} = numel(az);
    out{i, 3} = maes(1);
    out{i, 4} = rmses(1);
    out{i, 5} = map_names{bidx};
    out{i, 6} = best_mae;
    out{i, 7} = rmses(bidx);
    out{i, 8} = corrv(1);
    out{i, 9} = corrv(bidx);
end

R = cell2table(out, 'VariableNames', ...
    {'sequence_id', 'n_valid', 'raw_mae_deg', 'raw_rmse_deg', 'best_map', 'best_mae_deg', 'best_rmse_deg', 'raw_cos_corr', 'best_cos_corr'});
disp(R);
out_file = fullfile(root_dir, 'results', 'metrics', 'raw_srp', 'raw_srp_alignment_diagnosis.csv');
writetable(R, out_file);
fprintf('Saved alignment diagnosis: %s\n', out_file);
end
