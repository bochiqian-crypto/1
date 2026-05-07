function plot_gt_vs_best_non_nn()
% plot_gt_vs_best_non_nn
% Plot GT vs Raw-SRP vs best non-NN method on LOCATA task3/dicit.
%
% Output:
%   results/figures/gt_vs_best_non_nn/*.png
%   results/figures/gt_vs_best_non_nn/summary_mae.csv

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

% Candidate non-NN methods that may exist in results/metrics.
candidates = { ...
    'raw_srp', ...
    'raw_srp_wpe', ...
    'kf_raw', ...
    'pf_raw', ...
    'adaptive_raw', ...
    'kf_raw_wpe', ...
    'pf_raw_wpe', ...
    'adaptive_raw_wpe' ...
    };

best_tag = pick_best_method_local(root_dir, candidates);
fprintf('Best non-NN method selected: %s\n', best_tag);

raw_tag = 'raw_srp';
out_dir = fullfile(root_dir, 'results', 'figures', 'gt_vs_best_non_nn');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

rows = cell(height(T), 4);
for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    seq_id = char(T.sequence_id(i));

    raw_file = fullfile(root_dir, 'results', 'predictions', raw_tag, [seq_id '_' raw_tag '.mat']);
    best_file = fullfile(root_dir, 'results', 'predictions', best_tag, [seq_id '_' best_tag '.mat']);
    if exist(raw_file, 'file') ~= 2
        warning('Missing raw prediction: %s', raw_file);
        continue;
    end
    if exist(best_file, 'file') ~= 2
        warning('Missing best prediction: %s', best_file);
        continue;
    end

    A = load(raw_file, 'result');
    B = load(best_file, 'result');
    t = seq.timestamps(:);
    gt_deg = wrap_to_180_local(rad2deg(seq.gt.azimuth(:)));
    raw_deg = wrap_to_180_local(rad2deg(A.result.pred.azimuth(:)));
    best_deg = wrap_to_180_local(rad2deg(B.result.pred.azimuth(:)));

    n = min([numel(t), numel(gt_deg), numel(raw_deg), numel(best_deg)]);
    t = t(1:n);
    gt_deg = gt_deg(1:n);
    raw_deg = raw_deg(1:n);
    best_deg = best_deg(1:n);

    e_raw = abs(wrap_to_180_local(raw_deg - gt_deg));
    e_best = abs(wrap_to_180_local(best_deg - gt_deg));
    mae_raw = mean(e_raw(isfinite(e_raw)), 'omitnan');
    mae_best = mean(e_best(isfinite(e_best)), 'omitnan');

    fig = figure('Visible', 'off', 'Position', [100, 100, 1450, 760]);
    tiledlayout(2,1, 'Padding', 'compact', 'TileSpacing', 'compact');

    nexttile;
    hold on;
    plot(t, gt_deg, 'k-', 'LineWidth', 1.6, 'DisplayName', 'GT');
    plot(t, raw_deg, '-', 'Color', [0.85 0.35 0.10], 'LineWidth', 1.0, 'DisplayName', 'Raw SRP');
    plot(t, best_deg, '-', 'Color', [0.10 0.40 0.85], 'LineWidth', 1.0, 'DisplayName', ['Best Non-NN: ' strrep(best_tag, '_', '\_')]);
    grid on;
    xlabel('Time (s)');
    ylabel('Azimuth (deg)');
    title(sprintf('%s | GT vs Raw vs Best Non-NN', seq_id), 'Interpreter', 'none');
    legend('Location', 'best');

    nexttile;
    hold on;
    plot(t, e_raw, '-', 'Color', [0.85 0.35 0.10], 'LineWidth', 1.0, 'DisplayName', sprintf('|Err| Raw (MAE=%.2f)', mae_raw));
    plot(t, e_best, '-', 'Color', [0.10 0.40 0.85], 'LineWidth', 1.0, 'DisplayName', sprintf('|Err| Best (MAE=%.2f)', mae_best));
    grid on;
    xlabel('Time (s)');
    ylabel('Absolute Error (deg)');
    title('Absolute Error Timeline');
    legend('Location', 'best');

    out_png = fullfile(out_dir, [seq_id '_gt_raw_best_non_nn.png']);
    saveas(fig, out_png);
    close(fig);
    fprintf('Saved: %s\n', out_png);

    rows{i,1} = string(seq_id);
    rows{i,2} = mae_raw;
    rows{i,3} = mae_best;
    rows{i,4} = string(best_tag);
end

M = cell2table(rows, 'VariableNames', {'sequence_id', 'mae_raw_deg', 'mae_best_non_nn_deg', 'best_tag'});
M = M(~cellfun(@isempty, M.sequence_id), :);
summary_file = fullfile(out_dir, 'summary_mae.csv');
writetable(M, summary_file);
fprintf('Saved summary: %s\n', summary_file);
end

function tag = pick_best_method_local(root_dir, candidates)
best_mae = inf;
tag = '';
for i = 1:numel(candidates)
    t = candidates{i};
    metric_file = fullfile(root_dir, 'results', 'metrics', t, [t '_metrics.csv']);
    if exist(metric_file, 'file') ~= 2
        metric_file = fullfile(root_dir, 'results', 'metrics', t, 'raw_srp_metrics.csv');
    end
    if exist(metric_file, 'file') ~= 2
        continue;
    end
    T = readtable(metric_file);
    if ~ismember('mae_deg', T.Properties.VariableNames)
        continue;
    end
    m = mean(T.mae_deg, 'omitnan');
    if isfinite(m) && m < best_mae
        best_mae = m;
        tag = t;
    end
end
if isempty(tag)
    error('No non-NN metrics found under results/metrics.');
end
end

function y = wrap_to_180_local(x)
y = mod(x + 180, 360) - 180;
end

