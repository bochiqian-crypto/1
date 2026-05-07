function run_ssmusic_locata_tracking_eval()
% run_ssmusic_locata_tracking_eval
% Integrate SS-MUSIC frontend into LOCATA Task3 tracking chain:
%   SS-MUSIC raw -> KF / PF
% and compare with current strong baseline tags.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'scripts')));
addpath(genpath(fullfile(root_dir, 'src')));

raw_tag = 'raw_ssm';
kf_tag = 'kf_ssm';
pf_tag = 'pf_ssm';

cfg = struct( ...
    'freq_low', 200, ...
    'freq_high', 3000, ...
    'phat_beta', 0.7, ...
    'az_grid_deg', -180:4:176, ...
    'el_grid_deg', -60:4:60, ...
    'frame_stride', 1, ...
    'topK_candidates', 12, ...
    'cand_min_sep_deg', 10, ...
    'use_ss_music', true, ...
    'use_subband_coherence', false, ...
    'use_subband_coherence_fullspec', false, ...
    'ss_music_subarray_len', 8, ...
    'ss_music_subarray_step', 1, ...
    'ss_music_f0_hz', 1500, ...
    'ss_music_num_src', 1, ...
    'use_temporal_disambig', true, ...
    'disambig_score_weight', 0.35, ...
    'disambig_flip_penalty', deg2rad(35), ...
    'disambig_halfplane_penalty', deg2rad(12), ...
    'disambig_turn_deg', 45);

fprintf('\n=== SS-MUSIC raw frontend ===\n');
run_baseline_raw_srp(cfg, raw_tag);

fprintf('\n=== SS-MUSIC + KF tracking ===\n');
run_baseline_kf(raw_tag, kf_tag);

fprintf('\n=== SS-MUSIC + PF tracking ===\n');
run_baseline_pf(raw_tag, pf_tag);

% Build quick comparison table.
tags = { ...
    'raw_srp_beta07_disambig_flipguard_v1', ...
    raw_tag, ...
    kf_tag, ...
    pf_tag ...
    };
rows = {};
r = 0;
for i = 1:numel(tags)
    tag = tags{i};
    mf = metrics_file_local(root_dir, tag);
    if exist(mf, 'file') ~= 2
        continue;
    end
    T = readtable(mf);
    for k = 1:height(T)
        r = r + 1;
        rows{r,1} = string(tag); %#ok<AGROW>
        rows{r,2} = string(T.sequence_id(k)); %#ok<AGROW>
        rows{r,3} = T.mae_deg(k); %#ok<AGROW>
        rows{r,4} = T.rmse_deg(k); %#ok<AGROW>
        rows{r,5} = T.n_valid(k); %#ok<AGROW>
    end
end

if isempty(rows)
    warning('No metrics found for summary.');
    return;
end

D = cell2table(rows, 'VariableNames', {'tag','sequence_id','mae_deg','rmse_deg','n_valid'});
S = groupsummary(D, 'tag', 'mean', {'mae_deg','rmse_deg'});
S.Properties.VariableNames = {'tag','GroupCount','mean_mae_deg','mean_rmse_deg'};

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
out_detail = fullfile(out_dir, 'ssmusic_tracking_detail.csv');
out_sum = fullfile(out_dir, 'ssmusic_tracking_summary.csv');
writetable(D, out_detail);
writetable(S, out_sum);

disp(S);
fprintf('Saved: %s\n', out_detail);
fprintf('Saved: %s\n', out_sum);
end

function mf = metrics_file_local(root_dir, tag)
if strcmp(tag, 'raw_srp_beta07_disambig_flipguard_v1') || startsWith(tag, 'raw_')
    mf = fullfile(root_dir, 'results', 'metrics', tag, 'raw_srp_metrics.csv');
elseif startsWith(tag, 'kf')
    mf = fullfile(root_dir, 'results', 'metrics', tag, [tag '_metrics.csv']);
elseif startsWith(tag, 'pf')
    mf = fullfile(root_dir, 'results', 'metrics', tag, [tag '_metrics.csv']);
else
    mf = fullfile(root_dir, 'results', 'metrics', tag, [tag '_metrics.csv']);
end
end
