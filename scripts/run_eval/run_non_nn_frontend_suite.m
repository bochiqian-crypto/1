function run_non_nn_frontend_suite()
% run_non_nn_frontend_suite
% Evaluate non-NN frontends under same protocol:
% 1) WPE + SRP-PHAT
% 2) WPE + SRP-PHC (phase coherence)
% 3) WPE + SS-MUSIC

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'scripts')));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'frontend'));

base = struct( ...
    'wpe_audio_root', fullfile('data', 'wpe_audio', 'locata'), ...
    'freq_low', 200, ...
    'freq_high', 3000, ...
    'phat_beta', 0.7, ...
    'az_grid_deg', -180:4:176, ...
    'el_grid_deg', -60:4:60, ...
    'frame_stride', 1, ...
    'topK_candidates', 60, ...
    'cand_min_sep_deg', 10, ...
    'use_temporal_rerank', false, ...
    'temporal_mode', 'none', ...
    'use_viterbi_tracker', true, ...
    'viterbi_window', 10, ...
    'viterbi_topK', 60, ...
    'viterbi_w_obs', 1.0, ...
    'viterbi_w_trans', 0.05, ...
    'viterbi_delay_frames', 5, ...
    'viterbi_use_prev_anchor', false, ...
    'viterbi_prev_anchor_w', 0.0);

variants = { ...
    struct('tag', 'raw_srp_wpe_phat_v1', ...
           'cfg', merge_struct_local(base, struct('use_phase_coherence', false, 'use_ss_music', false))), ...
    struct('tag', 'raw_srp_wpe_phc_v1', ...
           'cfg', merge_struct_local(base, struct('use_phase_coherence', true, 'phase_coh_pair_power', 1.0, 'use_ss_music', false))), ...
    struct('tag', 'raw_srp_wpe_ssmusic_v1', ...
           'cfg', merge_struct_local(base, struct('use_ss_music', true, 'use_phase_coherence', false, 'ss_music_subarray_len', 8, 'ss_music_subarray_step', 1, 'ss_music_f0_hz', 1500, 'ss_music_num_src', 1))) ...
    };

rows = {};
r = 0;
for i = 1:numel(variants)
    v = variants{i};
    fprintf('\n=== Running %s ===\n', v.tag);
    run_baseline_raw_srp(v.cfg, v.tag);
    mf = fullfile(root_dir, 'results', 'metrics', v.tag, 'raw_srp_metrics.csv');
    C = readcell(mf);
    for k = 2:size(C, 1)
        r = r + 1;
        rows{r,1} = string(v.tag); %#ok<AGROW>
        rows{r,2} = string(C{k,1}); %#ok<AGROW>
        rows{r,3} = C{k,3}; %#ok<AGROW>
        rows{r,4} = C{k,4}; %#ok<AGROW>
        rows{r,5} = C{k,5}; %#ok<AGROW>
    end
end

D = cell2table(rows, 'VariableNames', {'variant','sequence_id','mae_deg','rmse_deg','n_valid'});
S = groupsummary(D, 'variant', 'mean', {'mae_deg','rmse_deg'});
S.Properties.VariableNames = {'variant','GroupCount','mean_mae_deg','mean_rmse_deg'};

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
out_d = fullfile(out_dir, 'non_nn_frontend_suite_detail.csv');
out_s = fullfile(out_dir, 'non_nn_frontend_suite_summary.csv');
writetable(D, out_d);
writetable(S, out_s);

disp(S);
fprintf('Saved: %s\n', out_d);
fprintf('Saved: %s\n', out_s);
end

function out = merge_struct_local(a, b)
out = a;
f = fieldnames(b);
for i = 1:numel(f)
    out.(f{i}) = b.(f{i});
end
end

