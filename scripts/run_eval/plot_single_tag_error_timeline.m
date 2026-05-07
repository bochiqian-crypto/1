function plot_single_tag_error_timeline(pred_tag, seq_key, out_subdir)
% plot_single_tag_error_timeline
% Plot GT/pred azimuth and frame-wise absolute error for one prediction tag.
%
% Example:
%   plot_single_tag_error_timeline('kf_rerun_e03_hybrid_v1_cand', 'recording2_dicit', 'rerun_20260422');

if nargin < 1 || isempty(pred_tag)
    pred_tag = 'kf_rerun_e03_hybrid_v1_cand';
end
if nargin < 2 || isempty(seq_key)
    seq_key = 'recording2_dicit';
end
if nargin < 3 || isempty(out_subdir)
    out_subdir = ['single_tag_timeline_' pred_tag];
end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));

index_file = fullfile(root_dir, 'data', 'index', 'sequence_index.csv');
T = load_sequence_index(index_file);
T = T(contains(lower(T.sequence_id), lower(seq_key)), :);
if isempty(T)
    error('Sequence key not found in index: %s', seq_key);
end

seq = load_sequence(char(T.prepared_file(1)));
seq_id = char(T.sequence_id(1));
tsec = seq.timestamps(:);
gt_deg = wrap_to_180_local(rad2deg(seq.gt.azimuth(:)));

pred_file = fullfile(root_dir, 'results', 'predictions', pred_tag, [seq_id '_' pred_tag '.mat']);
if exist(pred_file, 'file') ~= 2
    error('Prediction file missing: %s', pred_file);
end
S = load(pred_file, 'result');
pr_deg = wrap_to_180_local(rad2deg(S.result.pred.azimuth(:)));

n = min([numel(tsec), numel(gt_deg), numel(pr_deg)]);
tsec = tsec(1:n);
gt_deg = gt_deg(1:n);
pr_deg = pr_deg(1:n);
valid = isfinite(gt_deg) & isfinite(pr_deg);
err = abs(wrap_to_180_local(pr_deg - gt_deg));

out_dir = fullfile(root_dir, 'results', 'figures', out_subdir, ['timeline_' pred_tag]);
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

% Full timeline
f = figure('Visible', 'off', 'Position', [120, 80, 1500, 760]);
tiledlayout(2,1,'Padding','compact','TileSpacing','compact');
nexttile;
plot(tsec(valid), gt_deg(valid), 'k-', 'LineWidth', 1.4); hold on;
plot(tsec(valid), pr_deg(valid), '-', 'Color', [0.10 0.35 0.85], 'LineWidth', 1.1);
grid on; xlabel('Time (s)'); ylabel('Azimuth (deg)');
title(sprintf('%s | GT vs %s', seq_id, pred_tag), 'Interpreter', 'none');
legend({'GT', pred_tag}, 'Interpreter', 'none', 'Location', 'best');

nexttile;
plot(tsec(valid), err(valid), '-', 'Color', [0.85 0.30 0.15], 'LineWidth', 1.1); hold on;
yline(30, '--', 'Color', [0.3 0.3 0.3], 'LineWidth', 1.0);
yline(60, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
grid on; xlabel('Time (s)'); ylabel('|Azimuth Error| (deg)');
title(sprintf('%s | Frame-wise Absolute Error', pred_tag), 'Interpreter', 'none');

out_png = fullfile(out_dir, [seq_id '_' pred_tag '_timeline.png']);
out_fig = fullfile(out_dir, [seq_id '_' pred_tag '_timeline.fig']);
saveas(f, out_png);
savefig(f, out_fig);
close(f);

% Zoom 8-13s
t0 = 8.0; t1 = 13.0;
win = valid & tsec >= t0 & tsec <= t1;
fz = figure('Visible', 'off', 'Position', [120, 80, 1500, 760]);
tiledlayout(2,1,'Padding','compact','TileSpacing','compact');
nexttile;
plot(tsec(win), gt_deg(win), 'k-', 'LineWidth', 1.4); hold on;
plot(tsec(win), pr_deg(win), '-', 'Color', [0.10 0.35 0.85], 'LineWidth', 1.1);
grid on; xlabel('Time (s)'); ylabel('Azimuth (deg)');
title(sprintf('%s | Zoom %.1f-%.1fs', pred_tag, t0, t1), 'Interpreter', 'none');
legend({'GT', pred_tag}, 'Interpreter', 'none', 'Location', 'best');

nexttile;
plot(tsec(win), err(win), '-', 'Color', [0.85 0.30 0.15], 'LineWidth', 1.1); hold on;
yline(30, '--', 'Color', [0.3 0.3 0.3], 'LineWidth', 1.0);
yline(60, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
grid on; xlabel('Time (s)'); ylabel('|Azimuth Error| (deg)');
title(sprintf('%s | Error Zoom %.1f-%.1fs', pred_tag, t0, t1), 'Interpreter', 'none');

out_zoom = fullfile(out_dir, [seq_id '_' pred_tag '_timeline_zoom_8_13s.png']);
saveas(fz, out_zoom);
close(fz);

% Stats
rv = err(valid);
R = table( ...
    string(pred_tag), string(seq_id), ...
    mean(rv, 'omitnan'), sqrt(mean(rv.^2, 'omitnan')), ...
    prctile(rv, 50), prctile(rv, 90), prctile(rv, 95), ...
    mean(rv > 30, 'omitnan'), mean(rv > 60, 'omitnan'), ...
    'VariableNames', {'tag','sequence_id','mae_deg','rmse_deg','p50_deg','p90_deg','p95_deg','ratio_gt30','ratio_gt60'});
out_csv = fullfile(out_dir, [seq_id '_' pred_tag '_timeline_stats.csv']);
writetable(R, out_csv);

fprintf('Saved: %s\n', out_png);
fprintf('Saved: %s\n', out_zoom);
fprintf('Saved: %s\n', out_csv);
end

function y = wrap_to_180_local(x)
y = mod(x + 180, 360) - 180;
end
