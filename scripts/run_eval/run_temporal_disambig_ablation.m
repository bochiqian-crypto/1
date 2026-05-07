function run_temporal_disambig_ablation()
% run_temporal_disambig_ablation
% A/B test for Temporal Disambiguation and Re-ranking (TDR).

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'scripts')));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'frontend'));

base_cfg = struct( ...
    'freq_low', 200, ...
    'freq_high', 3000, ...
    'phat_beta', 0.7, ...
    'az_grid_deg', -180:4:176, ...
    'el_grid_deg', -60:4:60, ...
    'frame_stride', 1, ...
    'topK_candidates', 15, ...
    'cand_min_sep_deg', 10, ...
    'tdr_topK', 15, ...
    'tdr_silence_reset_sec', 1.0);

variants = { ...
    struct('tag', 'raw_srp_beta07_ab_base', ...
           'cfg', merge_struct_local(base_cfg, struct('use_temporal_rerank', false))), ...
    struct('tag', 'raw_srp_beta07_ab_smooth', ...
           'cfg', merge_struct_local(base_cfg, struct('use_temporal_rerank', true, 'tdr_w_obs', 1.0, 'tdr_w_smooth', 0.25, 'tdr_w_flip', 0.0))), ...
    struct('tag', 'raw_srp_beta07_ab_flip', ...
           'cfg', merge_struct_local(base_cfg, struct('use_temporal_rerank', true, 'tdr_w_obs', 1.0, 'tdr_w_smooth', 0.0, 'tdr_w_flip', 0.5))), ...
    struct('tag', 'raw_srp_beta07_tdr_v1', ...
           'cfg', merge_struct_local(base_cfg, struct('use_temporal_rerank', true, 'tdr_w_obs', 1.0, 'tdr_w_smooth', 0.15, 'tdr_w_flip', 0.5))) ...
    };

all_rows = {};
r = 0;
for i = 1:numel(variants)
    v = variants{i};
    fprintf('\n=== Running %s ===\n', v.tag);
    run_baseline_raw_srp(v.cfg, v.tag);

    metric_file = fullfile(root_dir, 'results', 'metrics', v.tag, 'raw_srp_metrics.csv');
    M = readtable(metric_file);
    F = compute_flip_rate_local(root_dir, v.tag, M.sequence_id);

    for k = 1:height(M)
        r = r + 1;
        all_rows{r,1} = string(v.tag); %#ok<AGROW>
        all_rows{r,2} = string(M.sequence_id(k)); %#ok<AGROW>
        all_rows{r,3} = M.mae_deg(k); %#ok<AGROW>
        all_rows{r,4} = M.rmse_deg(k); %#ok<AGROW>
        all_rows{r,5} = M.n_valid(k); %#ok<AGROW>
        all_rows{r,6} = F.flip_rate_gt150(k); %#ok<AGROW>
        all_rows{r,7} = F.n_jumps(k); %#ok<AGROW>
        all_rows{r,8} = F.n_flip_jumps(k); %#ok<AGROW>
    end
end

T = cell2table(all_rows, 'VariableNames', ...
    {'variant','sequence_id','mae_deg','rmse_deg','n_valid','flip_rate_gt150','n_jumps','n_flip_jumps'});
S = groupsummary(T, 'variant', 'mean', {'mae_deg','rmse_deg','flip_rate_gt150'});
S.Properties.VariableNames = {'variant','GroupCount','mean_mae_deg','mean_rmse_deg','mean_flip_rate_gt150'};

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
out_detail = fullfile(out_dir, 'temporal_disambig_ablation_detail.csv');
out_summary = fullfile(out_dir, 'temporal_disambig_ablation_summary.csv');
writetable(T, out_detail);
writetable(S, out_summary);

disp(S);
fprintf('Saved: %s\n', out_detail);
fprintf('Saved: %s\n', out_summary);
end

function F = compute_flip_rate_local(root_dir, tag, seq_ids)
n = numel(seq_ids);
flip_rate = nan(n, 1);
n_jumps = zeros(n, 1);
n_flips = zeros(n, 1);
for i = 1:n
    seq_id = char(seq_ids(i));
    pred_file = fullfile(root_dir, 'results', 'predictions', tag, [seq_id '_' tag '.mat']);
    S = load(pred_file, 'result');
    az = S.result.pred.azimuth(:);
    valid = find(isfinite(az));
    if numel(valid) < 2
        continue;
    end
    dv = diff(valid);
    keep = dv == 1;
    da = abs(rad2deg(wrap_to_pi_local(az(valid(2:end)) - az(valid(1:end-1)))));
    da = da(keep);
    if isempty(da)
        continue;
    end
    n_jumps(i) = numel(da);
    n_flips(i) = sum(da > 150);
    flip_rate(i) = n_flips(i) / n_jumps(i);
end
F = table(flip_rate, n_jumps, n_flips, 'VariableNames', {'flip_rate_gt150','n_jumps','n_flip_jumps'});
end

function out = merge_struct_local(a, b)
out = a;
f = fieldnames(b);
for i = 1:numel(f)
    out.(f{i}) = b.(f{i});
end
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2 * pi) - pi;
end
