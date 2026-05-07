function run_baseline_raw_srp(front_cfg_override, variant_tag)
% run_baseline_raw_srp
% Run a raw SRP-PHAT baseline on prepared LOCATA sequences.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
repo_root = fileparts(root_dir);

addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));
addpath(fullfile(root_dir, 'configs', 'frontend'));
addpath(fullfile(root_dir, 'configs', 'eval'));
addpath(repo_root);

data_cfg = locata_main();
front_cfg = srp_default();
eval_cfg = default_eval();
if nargin >= 1 && ~isempty(front_cfg_override)
    front_cfg = merge_struct_local(front_cfg, front_cfg_override);
end
if nargin >= 2 && ~isempty(variant_tag)
    tag = char(variant_tag);
else
    tag = 'raw_srp';
end

index_file = fullfile(root_dir, data_cfg.index_file);
if exist(index_file, 'file') ~= 2
    error('Sequence index not found. Run prepare_locata_sequences and build_sequence_index first.');
end

T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);
if isempty(T)
    error('No LOCATA prepared sequences found in index.');
end

out_pred_dir = fullfile(root_dir, 'results', 'predictions', tag);
out_metric_dir = fullfile(root_dir, 'results', 'metrics', tag);
if exist(out_pred_dir, 'dir') ~= 7, mkdir(out_pred_dir); end
if exist(out_metric_dir, 'dir') ~= 7, mkdir(out_metric_dir); end

metric_rows = cell(height(T), 5);
for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    seq = maybe_apply_audio_override_local(seq, front_cfg, root_dir);
    fprintf('Running Raw SRP on %s\n', seq.meta.sequence_id);

    pred_az = nan(numel(seq.timestamps), 1);
    pred_el = nan(numel(seq.timestamps), 1);
    score = nan(numel(seq.timestamps), 1);
    chosen_cand_idx = nan(numel(seq.timestamps), 1);
    max_cand = max(1, round(get_cfg_local(front_cfg, 'topK_candidates', 5)));
    cand_az_all = nan(numel(seq.timestamps), max_cand);
    cand_el_all = nan(numel(seq.timestamps), max_cand);
    cand_score_all = nan(numel(seq.timestamps), max_cand);
    step_idx = 1:max(1, front_cfg.frame_stride):numel(seq.timestamps);
    vad = load_vad_source_local(seq);
    prev_az = nan;
    tdr_state = struct('prev_az', nan, 'fatigue_count', 0, 'reset_count', 0);
    prev_frame_energy = nan;
    mht_state = struct();
    viterbi_state = struct();
    doa_tracker_state = struct();
    silence_count = 0;
    silence_reset_frames = max(1, round(get_cfg_local(front_cfg, 'tdr_silence_reset_sec', 1.0) * seq.fs / front_cfg.hop_len));

    for kk = 1:numel(step_idx)
        k = step_idx(kk);
        if ~isempty(vad)
            sample_idx = round(seq.timestamps_audio(k) * seq.fs) + 1;
            sample_idx = max(1, min(numel(vad), sample_idx));
            if vad(sample_idx) <= 0
                if get_cfg_local(front_cfg, 'use_temporal_rerank', false)
                    silence_count = silence_count + 1;
                    if silence_count >= silence_reset_frames
                        prev_az = nan;
                        tdr_state = struct('prev_az', nan, 'fatigue_count', 0, 'reset_count', 0);
                        prev_frame_energy = nan;
                        mht_state = struct();
                        viterbi_state = struct();
                        doa_tracker_state = struct();
                    end
                end
                continue;
            end
        end
        silence_count = 0;
        frame = get_frame_slice(seq, k, front_cfg);
        mic_xyz = squeeze(seq.mic_xyz_all(k, :, :));
        [az_raw, el, s, cand_az, cand_el, cand_score, doa_tracker_state] = estimate_doa_srp_locata(frame.audio, seq.fs, mic_xyz, front_cfg, doa_tracker_state);
        az = wrap_to_pi_local(front_cfg.az_sign * az_raw + front_cfg.az_bias_rad);
        cand_az_out = wrap_to_pi_local(front_cfg.az_sign * cand_az + front_cfg.az_bias_rad);
        nk = min([numel(cand_az_out), numel(cand_score), max_cand]);
        if nk > 0
            cand_az_all(k, 1:nk) = cand_az_out(1:nk);
            cand_el_all(k, 1:nk) = cand_el(1:nk);
            cand_score_all(k, 1:nk) = cand_score(1:nk);
        end
        mode = lower(string(get_cfg_local(front_cfg, 'temporal_mode', 'none')));
        if get_cfg_local(front_cfg, 'use_temporal_rerank', false) && ~isempty(cand_az_out)
            if mode == "onset"
                cur_e = mean(frame.audio(:).^2) + 1e-12;
                if isfinite(prev_frame_energy)
                    onset_db = 10 * log10(cur_e / max(prev_frame_energy, 1e-12));
                else
                    onset_db = 0;
                end
                [az, el, s, pick] = rerank_doa_candidates_onset(cand_az_out, cand_el, cand_score, prev_az, onset_db, front_cfg);
                prev_frame_energy = cur_e;
            elseif mode == "mht3"
                [az, el, s, pick, mht_state] = mht_select_doa_candidate(cand_az_out, cand_el, cand_score, mht_state, front_cfg);
            elseif mode == "viterbi"
                [az, el, s, pick, viterbi_state] = viterbi_doa_tracker(cand_az_out, cand_el, cand_score, viterbi_state, front_cfg);
            else
                [az, el, s, pick, ~, tdr_state] = rerank_doa_candidates(cand_az_out, cand_el, cand_score, prev_az, front_cfg, tdr_state);
            end
            chosen_cand_idx(k) = pick;
        elseif front_cfg.use_temporal_disambig && ~isempty(cand_az_out)
            [az, el, s, pick] = pick_candidate_local(cand_az_out, cand_el, cand_score, prev_az, front_cfg);
            chosen_cand_idx(k) = pick;
        else
            pick = 1; %#ok<NASGU>
        end
        pred_az(k) = az;
        pred_el(k) = el;
        score(k) = s;
        prev_az = az;
        tdr_state.prev_az = prev_az;
    end

    result = struct();
    result.sequence_id = seq.meta.sequence_id;
    result.method_name = tag;
    result.timestamps = seq.timestamps;
    result.pred = struct( ...
        'azimuth', pred_az, ...
        'elevation', pred_el, ...
        'score', score, ...
        'chosen_cand_idx', chosen_cand_idx, ...
        'cand_az', cand_az_all, ...
        'cand_el', cand_el_all, ...
        'cand_score', cand_score_all);
    result.config = struct('data', data_cfg, 'frontend', front_cfg);

    pred_file = fullfile(out_pred_dir, [seq.meta.sequence_id '_' tag '.mat']);
    save_sequence_result(pred_file, result);

    metrics = evaluate_sequence(result, seq, eval_cfg);
    metric_rows{i, 1} = string(metrics.sequence_id);
    metric_rows{i, 2} = string(metrics.method_name);
    metric_rows{i, 3} = metrics.mae;
    metric_rows{i, 4} = metrics.rmse;
    metric_rows{i, 5} = metrics.n_valid;
    fprintf('  MAE=%.3f deg | RMSE=%.3f deg | valid=%d\n', metrics.mae, metrics.rmse, metrics.n_valid);
end

M = cell2table(metric_rows, 'VariableNames', {'sequence_id', 'method_name', 'mae_deg', 'rmse_deg', 'n_valid'});
metric_file = fullfile(out_metric_dir, 'raw_srp_metrics.csv');
writetable(M, metric_file);
fprintf('Saved baseline metrics: %s\n', metric_file);
end

function out = merge_struct_local(base, override)
out = base;
f = fieldnames(override);
for i = 1:numel(f)
    out.(f{i}) = override.(f{i});
end
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2 * pi) - pi;
end

function v = get_cfg_local(cfg, name, default_v)
if isfield(cfg, name)
    v = cfg.(name);
else
    v = default_v;
end
end

function [az, el, s, pick] = pick_candidate_local(cand_az, cand_el, cand_score, prev_az, cfg)
if isempty(cand_az)
    az = NaN; el = NaN; s = NaN; pick = NaN; return;
end
if ~isfinite(prev_az)
    [s, pick] = max(cand_score);
    az = cand_az(pick);
    el = cand_el(pick);
    return;
end

score_norm = cand_score - min(cand_score);
if max(score_norm) > 0
    score_norm = score_norm / max(score_norm);
end
cost = zeros(numel(cand_az), 1);
flip_pen = get_cfg_local(cfg, 'disambig_flip_penalty', deg2rad(35));
half_pen = get_cfg_local(cfg, 'disambig_halfplane_penalty', deg2rad(12));
turn_th = deg2rad(get_cfg_local(cfg, 'disambig_turn_deg', 45));
for i = 1:numel(cand_az)
    da = abs(wrap_to_pi_local(cand_az(i) - prev_az));
    % Penalize 180-degree alternatives unless temporal evidence is strong.
    dflip = abs(abs(wrap_to_pi_local(cand_az(i) - prev_az)) - pi);
    flip_cost = flip_pen * exp(-0.5 * (dflip / deg2rad(15))^2);

    % Crossing front/back half-planes is discouraged for small turns.
    half_cross = (cos(prev_az) * cos(cand_az(i)) < 0);
    if half_cross && da < turn_th
        half_cost = half_pen * (1 - da / max(turn_th, 1e-6));
    else
        half_cost = 0;
    end

    cost(i) = da + flip_cost + half_cost - cfg.disambig_score_weight * score_norm(i);
end
[~, pick] = min(cost);
az = cand_az(pick);
el = cand_el(pick);
s = cand_score(pick);
end

function vad = load_vad_source_local(seq)
vad = [];
if ~isfield(seq, 'meta') || ~isfield(seq.meta, 'array_path') || ~isfield(seq.meta, 'source_name')
    return;
end
vad_file = fullfile(seq.meta.array_path, ['VAD_source_' seq.meta.source_name '.txt']);
if exist(vad_file, 'file') ~= 2
    return;
end
opts = delimitedTextImportOptions('DataLines', [2, Inf], 'Delimiter', {',',';','\t',' '});
opts.ConsecutiveDelimitersRule = 'join';
opts.ExtraColumnsRule = 'ignore';
opts.EmptyLineRule = 'read';
opts.VariableNames = {'vad'};
opts.VariableTypes = {'double'};
T = readtable(vad_file, opts);
vad = T.vad;
end

function seq = maybe_apply_audio_override_local(seq, cfg, root_dir)
% Optional audio remap for experiments such as WPE-enhanced waveform sets.
% If cfg.wpe_audio_root is set, try replacing ".../data/raw/locata/..." with
% "<root_dir>/<wpe_audio_root>/...".
if ~isfield(cfg, 'wpe_audio_root') || isempty(cfg.wpe_audio_root)
    return;
end
if ~isfield(seq, 'audio_path') || ~ischar(seq.audio_path)
    return;
end

raw_token = ['data' filesep 'raw' filesep 'locata' filesep];
p = strrep(seq.audio_path, '/', filesep);
idx = strfind(lower(p), lower(raw_token));
if isempty(idx)
    return;
end
tail = p((idx(1) + numel(raw_token)):end);
wpe_root = cfg.wpe_audio_root;
if ~isabsolute_local(wpe_root)
    wpe_root = fullfile(root_dir, wpe_root);
end
new_path = fullfile(wpe_root, tail);
if exist(new_path, 'file') ~= 2
    warning('WPE audio override not found: %s', new_path);
    return;
end

[audio, fs] = audioread(new_path);
seq.audio = audio;
seq.fs = fs;
seq.audio_path = new_path;
end

function tf = isabsolute_local(p)
if isempty(p)
    tf = false;
    return;
end
tf = (~isempty(regexp(p, '^[A-Za-z]:[\\/]', 'once')) || startsWith(p, filesep));
end
