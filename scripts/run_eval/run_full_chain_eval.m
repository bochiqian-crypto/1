function run_full_chain_eval(raw_best_tag, nn_tag, out_subdir, include_thar, thar_tag)
% run_full_chain_eval
% End-to-end evaluation + visualization pipeline:
% 1) GT-vs-pred lines
% 2) Error CDF comparison
% 3) Jump/Flip/Recovery comparison
%
% Defaults:
%   raw_best_tag auto-selected from non-NN candidates by lowest mean MAE
%   nn_tag   = adaptive_e03cand_best_safe_cand
%   include_thar = false (default)
%   thar_tag = adaptive_e03cand_thar_bestopt_cand

if nargin < 2 || isempty(nn_tag), nn_tag = 'adaptive_e03cand_best_safe_cand'; end
if nargin < 3 || isempty(out_subdir), out_subdir = 'full_chain_eval'; end
if nargin < 4 || isempty(include_thar), include_thar = false; end
if nargin < 5 || isempty(thar_tag), thar_tag = 'adaptive_e03cand_thar_bestopt_cand'; end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
if nargin < 1 || isempty(raw_best_tag)
    raw_best_tag = pick_best_non_nn_tag_local(root_dir);
end

fprintf('Full chain eval tags:\n');
fprintf('  Raw-best : %s\n', raw_best_tag);
fprintf('  NN-noTHAR: %s\n', nn_tag);
if include_thar
    fprintf('  NN-THAR  : %s\n', thar_tag);
end

% 1) line plots
plot_gt_vs_prediction_line(raw_best_tag, fullfile(out_subdir, 'lines_raw_best'));
plot_gt_vs_prediction_line(nn_tag, fullfile(out_subdir, 'lines_nn_nothar'));
if include_thar
    plot_gt_vs_prediction_line(thar_tag, fullfile(out_subdir, 'lines_nn_thar'));
end

% 2) CDF
if include_thar
    tags = {raw_best_tag, nn_tag, thar_tag};
    labels = {'Raw-best', 'NN-noTHAR', 'NN-THAR'};
    cdf_name = 'error_cdf_compare_3way';
    stb_name = 'jump_flip_compare_3way';
else
    tags = {raw_best_tag, nn_tag};
    labels = {'Raw-best', 'NN-noTHAR'};
    cdf_name = 'error_cdf_compare_2way';
    stb_name = 'jump_flip_compare_2way';
end
plot_error_cdf_compare(tags, labels, out_subdir, cdf_name);

% 3) jump/flip
plot_jump_flip_compare(tags, labels, out_subdir, stb_name);

% 4) merge key summaries
out_dir = fullfile(root_dir, 'results', 'figures', out_subdir);
cdf_csv = fullfile(out_dir, [cdf_name '.csv']);
stb_csv = fullfile(out_dir, [stb_name '.csv']);
if exist(cdf_csv, 'file') == 2 && exist(stb_csv, 'file') == 2
    C = readtable(cdf_csv);
    S = readtable(stb_csv);
    K = outerjoin(C, S, 'Keys', {'method_tag','label'}, 'MergeKeys', true);
    out_csv = fullfile(out_dir, 'full_chain_summary.csv');
    writetable(K, out_csv);
    fprintf('Saved merged summary: %s\n', out_csv);
end

fprintf('Done: full chain evaluation and visualization.\n');
end

function best_tag = pick_best_non_nn_tag_local(root_dir)
cands = {'adaptive_raw_wpe', 'adaptive_raw', 'pf_raw_wpe', 'kf_raw_wpe', 'pf_raw', 'kf_raw', 'raw_srp_wpe', 'raw_srp'};
best_tag = '';
best_mae = inf;
for i = 1:numel(cands)
    tag = cands{i};
    mf = fullfile(root_dir, 'results', 'metrics', tag, [tag '_metrics.csv']);
    if exist(mf, 'file') ~= 2, continue; end
    C = readcell(mf);
    if size(C,1) < 2 || size(C,2) < 3, continue; end
    v = nan(size(C,1)-1,1);
    for r = 2:size(C,1)
        x = C{r,3};
        if isnumeric(x), v(r-1) = x; else, v(r-1) = str2double(string(x)); end
    end
    mae = mean(v, 'omitnan');
    if isfinite(mae) && mae < best_mae
        best_mae = mae;
        best_tag = tag;
    end
end
if isempty(best_tag)
    error('Cannot auto-pick raw best tag. Please pass raw_best_tag manually.');
end
end
