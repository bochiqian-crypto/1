function compare_tdr_peak_rank_and_hit()
% compare_tdr_peak_rank_and_hit
% Compare Base(top-1 raw score) vs TDR_v1 on:
% 1) true peak rank shift under re-ranking
% 2) Top-1 Hit@8deg (prediction-level)

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
repo_root = fileparts(root_dir);

addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));
addpath(fullfile(root_dir, 'configs', 'frontend'));
addpath(repo_root);

data_cfg = locata_main();
cfg = srp_default();
cfg.freq_low = 200;
cfg.freq_high = 3000;
cfg.phat_beta = 0.7;
cfg.frame_stride = 1;
cfg.topK_candidates = 15;
cfg.tdr_topK = 15;
cfg.use_temporal_rerank = true;
cfg.tdr_w_obs = 1.0;
cfg.tdr_w_smooth = 0.15;
cfg.tdr_w_flip = 0.5;
cfg.tdr_flip_window_deg = [160, 200];
cfg.tdr_silence_reset_sec = 1.0;

index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);

rows = cell(height(T), 16);
for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    seq_id = char(T.sequence_id(i));
    fprintf('Analyzing rank shift on %s\n', seq_id);

    vad = load_vad_source_local(seq);
    step_idx = 1:max(1, cfg.frame_stride):numel(seq.timestamps);
    prev_az_tdr = nan;
    silence_count = 0;
    silence_reset_frames = max(1, round(cfg.tdr_silence_reset_sec * seq.fs / cfg.hop_len));

    n_voiced = 0;
    n_true = 0;
    base_rank = [];
    tdr_rank = [];
    improved = 0;
    worsened = 0;
    unchanged = 0;

    for kk = 1:numel(step_idx)
        k = step_idx(kk);
        is_voice = true;
        if ~isempty(vad)
            sample_idx = round(seq.timestamps_audio(k) * seq.fs) + 1;
            sample_idx = max(1, min(numel(vad), sample_idx));
            is_voice = vad(sample_idx) > 0;
        end
        if ~is_voice
            silence_count = silence_count + 1;
            if silence_count >= silence_reset_frames
                prev_az_tdr = nan;
            end
            continue;
        end
        silence_count = 0;
        if ~isfinite(seq.gt.azimuth(k))
            continue;
        end

        n_voiced = n_voiced + 1;
        frame = get_frame_slice(seq, k, cfg);
        mic_xyz = squeeze(seq.mic_xyz_all(k, :, :));
        [~, ~, ~, cand_az, cand_el, cand_score] = estimate_doa_srp_locata(frame.audio, seq.fs, mic_xyz, cfg);
        if isempty(cand_az)
            continue;
        end

        cand_az = wrap_to_pi_local(cfg.az_sign * cand_az + cfg.az_bias_rad);
        gt_az = seq.gt.azimuth(k);
        az_err_deg = abs(rad2deg(wrap_to_pi_local(cand_az - gt_az)));
        [min_err, true_idx] = min(az_err_deg);
        if min_err > 8
            [best_az, ~, ~] = rerank_doa_candidates(cand_az, cand_el, cand_score, prev_az_tdr, cfg);
            prev_az_tdr = best_az;
            continue;
        end

        n_true = n_true + 1;
        b_rank = true_idx;
        [best_az, ~, ~, ~, dbg] = rerank_doa_candidates(cand_az, cand_el, cand_score, prev_az_tdr, cfg);
        prev_az_tdr = best_az;
        if isfield(dbg, 'cost') && all(isfinite(dbg.cost))
            [~, ord] = sort(dbg.cost, 'ascend');
            t_rank = find(ord == true_idx, 1);
        else
            t_rank = b_rank;
        end

        base_rank(end+1,1) = b_rank; %#ok<AGROW>
        tdr_rank(end+1,1) = t_rank; %#ok<AGROW>
        if t_rank < b_rank
            improved = improved + 1;
        elseif t_rank > b_rank
            worsened = worsened + 1;
        else
            unchanged = unchanged + 1;
        end
    end

    pred_base_file = fullfile(root_dir, 'results', 'predictions', 'raw_srp_beta07_ab_base', [seq_id '_raw_srp_beta07_ab_base.mat']);
    pred_tdr_file = fullfile(root_dir, 'results', 'predictions', 'raw_srp_beta07_tdr_v1', [seq_id '_raw_srp_beta07_tdr_v1.mat']);
    hit_base = compute_hit_local(pred_base_file, seq, 8);
    hit_tdr = compute_hit_local(pred_tdr_file, seq, 8);

    rows{i,1} = string(seq_id);
    rows{i,2} = n_voiced;
    rows{i,3} = n_true;
    rows{i,4} = mean(base_rank, 'omitnan');
    rows{i,5} = median(base_rank, 'omitnan');
    rows{i,6} = mean(tdr_rank, 'omitnan');
    rows{i,7} = median(tdr_rank, 'omitnan');
    rows{i,8} = improved;
    rows{i,9} = worsened;
    rows{i,10} = unchanged;
    rows{i,11} = improved / max(n_true, 1);
    rows{i,12} = worsened / max(n_true, 1);
    rows{i,13} = hit_base;
    rows{i,14} = hit_tdr;
    rows{i,15} = hit_tdr - hit_base;
    rows{i,16} = datestr(now, 'yyyy-mm-dd HH:MM:SS');
end

R = cell2table(rows, 'VariableNames', ...
    {'sequence_id','n_voiced','n_true_in_top15_tol8', ...
     'base_true_rank_mean','base_true_rank_median', ...
     'tdr_true_rank_mean','tdr_true_rank_median', ...
     'rank_improved_frames','rank_worsened_frames','rank_unchanged_frames', ...
     'rank_improved_ratio','rank_worsened_ratio', ...
     'hit8_base_top1','hit8_tdr_top1','hit8_delta', 'timestamp'});
R = R(~cellfun(@isempty, R.sequence_id), :);

G = table();
if ~isempty(R)
    G.sequence_id = "ALL";
    G.n_voiced = sum(R.n_voiced);
    G.n_true_in_top15_tol8 = sum(R.n_true_in_top15_tol8);
    G.base_true_rank_mean = mean(R.base_true_rank_mean, 'omitnan');
    G.base_true_rank_median = median(R.base_true_rank_median, 'omitnan');
    G.tdr_true_rank_mean = mean(R.tdr_true_rank_mean, 'omitnan');
    G.tdr_true_rank_median = median(R.tdr_true_rank_median, 'omitnan');
    G.rank_improved_frames = sum(R.rank_improved_frames);
    G.rank_worsened_frames = sum(R.rank_worsened_frames);
    G.rank_unchanged_frames = sum(R.rank_unchanged_frames);
    G.rank_improved_ratio = G.rank_improved_frames / max(sum(R.n_true_in_top15_tol8), 1);
    G.rank_worsened_ratio = G.rank_worsened_frames / max(sum(R.n_true_in_top15_tol8), 1);
    G.hit8_base_top1 = mean(R.hit8_base_top1, 'omitnan');
    G.hit8_tdr_top1 = mean(R.hit8_tdr_top1, 'omitnan');
    G.hit8_delta = G.hit8_tdr_top1 - G.hit8_base_top1;
    G.timestamp = string(datestr(now, 'yyyy-mm-dd HH:MM:SS'));
end

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
out_seq = fullfile(out_dir, 'tdr_peak_rank_hit8_by_sequence.csv');
out_all = fullfile(out_dir, 'tdr_peak_rank_hit8_overall.csv');
writetable(R, out_seq);
writetable(G, out_all);

disp(R(:, {'sequence_id','base_true_rank_mean','tdr_true_rank_mean','rank_improved_ratio','hit8_base_top1','hit8_tdr_top1','hit8_delta'}));
disp(G(:, {'sequence_id','base_true_rank_mean','tdr_true_rank_mean','rank_improved_ratio','hit8_base_top1','hit8_tdr_top1','hit8_delta'}));
fprintf('Saved: %s\n', out_seq);
fprintf('Saved: %s\n', out_all);
end

function hit = compute_hit_local(pred_file, seq, tol_deg)
hit = NaN;
if exist(pred_file, 'file') ~= 2
    return;
end
S = load(pred_file, 'result');
pred = S.result.pred.azimuth(:);
gt = seq.gt.azimuth(:);
m = isfinite(pred) & isfinite(gt);
if ~any(m)
    return;
end
err = abs(rad2deg(wrap_to_pi_local(pred(m) - gt(m))));
hit = mean(err <= tol_deg);
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2 * pi) - pi;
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
