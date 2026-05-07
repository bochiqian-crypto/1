function plot_mae_compare_candidates(base_prefix, best_prefix, out_name)
% plot_mae_compare_candidates
% Visualize MAE comparison for KF/PF/Adaptive between two candidate tags.
%
% Example:
%   plot_mae_compare_candidates('e03cand', 'e03cand_best_safe', ...
%       'mae_compare_e03cand_vs_best_safe');

if nargin < 1 || isempty(base_prefix), base_prefix = 'e03cand'; end
if nargin < 2 || isempty(best_prefix), best_prefix = 'e03cand_best_safe'; end
if nargin < 3 || isempty(out_name)
    out_name = sprintf('mae_compare_%s_vs_%s', base_prefix, best_prefix);
end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
metrics_root = fullfile(root_dir, 'results', 'metrics');
fig_root = fullfile(root_dir, 'results', 'figures', 'mae_compare');
if exist(fig_root, 'dir') ~= 7, mkdir(fig_root); end

methods = {'kf', 'pf', 'adaptive'};
labels = {'KF', 'PF', 'Adaptive'};
mae_base = nan(1, numel(methods));
mae_best = nan(1, numel(methods));

for i = 1:numel(methods)
    m = methods{i};
    tag_base = sprintf('%s_%s_cand', m, base_prefix);
    tag_best = sprintf('%s_%s_cand', m, best_prefix);
    f_base = fullfile(metrics_root, tag_base, [tag_base '_metrics.csv']);
    f_best = fullfile(metrics_root, tag_best, [tag_best '_metrics.csv']);
    mae_base(i) = mean_mae_from_csv_local(f_base);
    mae_best(i) = mean_mae_from_csv_local(f_best);
end

f = figure('Color', 'w', 'Position', [120, 120, 920, 520]);
X = 1:numel(methods);
Y = [mae_base(:), mae_best(:)];
b = bar(X, Y, 'grouped');
b(1).FaceColor = [0.60, 0.60, 0.60];
b(2).FaceColor = [0.18, 0.52, 0.82];
set(gca, 'XTick', X, 'XTickLabel', labels, 'FontSize', 12);
ylabel('MAE (deg)');
title(sprintf('MAE Comparison: %s vs %s', base_prefix, best_prefix), 'Interpreter', 'none');
grid on;
legend({base_prefix, best_prefix}, 'Interpreter', 'none', 'Location', 'northoutside', 'Orientation', 'horizontal');

for i = 1:numel(X)
    text(X(i)-0.14, mae_base(i)+0.03, sprintf('%.3f', mae_base(i)), 'FontSize', 10, 'HorizontalAlignment', 'center');
    text(X(i)+0.14, mae_best(i)+0.03, sprintf('%.3f', mae_best(i)), 'FontSize', 10, 'HorizontalAlignment', 'center');
end

png_file = fullfile(fig_root, [out_name '.png']);
fig_file = fullfile(fig_root, [out_name '.fig']);
saveas(f, png_file);
savefig(f, fig_file);

delta = mae_best - mae_base;
T = table(string(labels(:)), mae_base(:), mae_best(:), delta(:), ...
    'VariableNames', {'method','mae_base_deg','mae_best_deg','delta_best_minus_base_deg'});
csv_file = fullfile(fig_root, [out_name '.csv']);
writetable(T, csv_file);

fprintf('Saved figure: %s\n', png_file);
fprintf('Saved summary: %s\n', csv_file);
end

function m = mean_mae_from_csv_local(csv_file)
if exist(csv_file, 'file') ~= 2
    error('Missing metrics file: %s', csv_file);
end
C = readcell(csv_file);
if size(C,2) < 3 || size(C,1) < 2
    error('Invalid metrics csv layout: %s', csv_file);
end
vals = nan(size(C,1)-1, 1);
for i = 2:size(C,1)
    v = C{i,3};
    if isnumeric(v)
        vals(i-1) = v;
    else
        vals(i-1) = str2double(string(v));
    end
end
m = mean(vals, 'omitnan');
end
