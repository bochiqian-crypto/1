function plot_gt_vs_prediction_line(pred_tag, out_subdir)
% plot_gt_vs_prediction_line
% Plot line charts of GT azimuth vs predicted azimuth for LOCATA dev/task3/dicit.
%
% Inputs:
%   pred_tag   prediction folder tag under results/predictions
%   out_subdir output sub-folder under results/figures

if nargin < 1 || isempty(pred_tag)
    pred_tag = 'adaptive_e03cand_best_safe_cand';
end
if nargin < 2 || isempty(out_subdir)
    out_subdir = ['gt_vs_pred_line_' pred_tag];
end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));

data_cfg = locata_main();
index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);
if isempty(T)
    error('No LOCATA dicit sequences found in index.');
end

pred_dir = fullfile(root_dir, 'results', 'predictions', pred_tag);
if exist(pred_dir, 'dir') ~= 7
    error('Prediction directory not found: %s', pred_dir);
end
out_dir = fullfile(root_dir, 'results', 'figures', out_subdir);
if exist(out_dir, 'dir') ~= 7, mkdir(out_dir); end

rows = cell(height(T), 4);
for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    seq_id = char(T.sequence_id(i));
    pred_file = fullfile(pred_dir, [seq_id '_' pred_tag '.mat']);
    if exist(pred_file, 'file') ~= 2
        warning('Missing prediction: %s', pred_file);
        continue;
    end

    P = load(pred_file, 'result');
    t = seq.timestamps(:);
    gt_deg = wrap_to_180_local(rad2deg(seq.gt.azimuth(:)));
    pr_deg = wrap_to_180_local(rad2deg(P.result.pred.azimuth(:)));

    n = min([numel(t), numel(gt_deg), numel(pr_deg)]);
    t = t(1:n);
    gt_deg = gt_deg(1:n);
    pr_deg = pr_deg(1:n);

    err = abs(wrap_to_180_local(pr_deg - gt_deg));
    mae = mean(err(isfinite(err)), 'omitnan');
    rmse = sqrt(mean((err(isfinite(err))).^2, 'omitnan'));

    f = figure('Color', 'w', 'Position', [120, 120, 1200, 420]);
    plot(t, gt_deg, 'k-', 'LineWidth', 1.6); hold on;
    plot(t, pr_deg, '-', 'Color', [0.12, 0.47, 0.71], 'LineWidth', 1.2);
    xlabel('Time (s)');
    ylabel('Azimuth (deg)');
    title(sprintf('%s | GT vs %s | MAE=%.3f deg', seq_id, pred_tag, mae), 'Interpreter', 'none');
    legend({'GT', pred_tag}, 'Interpreter', 'none', 'Location', 'best');
    grid on;

    out_png = fullfile(out_dir, [seq_id '_gt_vs_' pred_tag '.png']);
    out_fig = fullfile(out_dir, [seq_id '_gt_vs_' pred_tag '.fig']);
    saveas(f, out_png);
    savefig(f, out_fig);
    close(f);

    rows(i,:) = {string(seq_id), mae, rmse, n};
end

M = cell2table(rows, 'VariableNames', {'sequence_id','mae_deg','rmse_deg','n_frames'});
M = M(~cellfun(@isempty, cellstr(M.sequence_id)), :);
csv_file = fullfile(out_dir, ['summary_' pred_tag '.csv']);
writetable(M, csv_file);
fprintf('Saved plots to: %s\n', out_dir);
fprintf('Saved summary: %s\n', csv_file);
end

function a = wrap_to_180_local(a)
a = mod(a + 180, 360) - 180;
end
