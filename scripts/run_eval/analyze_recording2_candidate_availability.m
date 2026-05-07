function analyze_recording2_candidate_availability()
% analyze_recording2_candidate_availability
% Diagnose whether recording2 failures come from:
% (A) true-direction candidate missing from Top-K, or
% (B) candidate present but not selected by temporal logic.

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
cfg.use_subband_coherence = true;
cfg.subband_edges_hz = [200 1000; 1000 2000; 2000 3000];
cfg.subband_consistency_lambda = 0.35;

tol_deg = 8;
index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), 'recording2_dicit'), :);
if isempty(T)
    error('recording2_dicit not found.');
end
seq = load_sequence(char(T.prepared_file(1)));
seq_id = char(T.sequence_id(1));

vad = load_vad_source_local(seq);
step_idx = 1:max(1, cfg.frame_stride):numel(seq.timestamps);

rows = {};
r = 0;
for kk = 1:numel(step_idx)
    k = step_idx(kk);
    if ~isempty(vad)
        sample_idx = round(seq.timestamps_audio(k) * seq.fs) + 1;
        sample_idx = max(1, min(numel(vad), sample_idx));
        if vad(sample_idx) <= 0
            continue;
        end
    end
    if ~isfinite(seq.gt.azimuth(k))
        continue;
    end

    frame = get_frame_slice(seq, k, cfg);
    mic_xyz = squeeze(seq.mic_xyz_all(k, :, :));
    [~, ~, ~, cand_az, cand_el, cand_score] = estimate_doa_srp_locata(frame.audio, seq.fs, mic_xyz, cfg);
    if isempty(cand_az)
        continue;
    end
    cand_az_out = wrap_to_180_local(rad2deg(cfg.az_sign * cand_az + cfg.az_bias_rad));
    gt_az_deg = wrap_to_180_local(rad2deg(seq.gt.azimuth(k)));
    err = abs(wrap_to_180_local(cand_az_out - gt_az_deg));
    [min_err, idx] = min(err);

    in_topK = min_err <= tol_deg;
    rank = NaN;
    cand_s = NaN;
    if in_topK
        rank = idx;
        cand_s = cand_score(idx);
    end

    [~, idx_top1] = max(cand_score);
    top1_az = cand_az_out(idx_top1);
    top1_err = abs(wrap_to_180_local(top1_az - gt_az_deg));

    r = r + 1;
    rows{r,1} = string(seq_id); %#ok<AGROW>
    rows{r,2} = k; %#ok<AGROW>
    rows{r,3} = seq.timestamps(k); %#ok<AGROW>
    rows{r,4} = gt_az_deg; %#ok<AGROW>
    rows{r,5} = in_topK; %#ok<AGROW>
    rows{r,6} = rank; %#ok<AGROW>
    rows{r,7} = min_err; %#ok<AGROW>
    rows{r,8} = cand_s; %#ok<AGROW>
    rows{r,9} = top1_az; %#ok<AGROW>
    rows{r,10} = top1_err; %#ok<AGROW>
    rows{r,11} = cand_score(idx_top1); %#ok<AGROW>
end

F = cell2table(rows, 'VariableNames', ...
    {'sequence_id','frame_idx','timestamp_s','gt_az_deg','truth_in_top15_tol8','truth_rank','truth_err_deg', ...
     'truth_score','top1_az_deg','top1_err_deg','top1_score'});

has_truth = F.truth_in_top15_tol8;
run_truth = max_run_length_local(has_truth);
run_missing = max_run_length_local(~has_truth);
hit_top1 = mean(F.top1_err_deg <= tol_deg, 'omitnan');

S = table();
S.sequence_id = string(seq_id);
S.n_frames = height(F);
S.tol_deg = tol_deg;
S.truth_in_top15_ratio = mean(has_truth);
S.truth_missing_ratio = mean(~has_truth);
S.truth_rank_mean_when_present = mean(F.truth_rank(has_truth), 'omitnan');
S.truth_rank_median_when_present = median(F.truth_rank(has_truth), 'omitnan');
S.top1_hit_tol_ratio = hit_top1;
S.max_consecutive_truth_present = run_truth;
S.max_consecutive_truth_missing = run_missing;
S.mean_truth_score_when_present = mean(F.truth_score(has_truth), 'omitnan');
S.mean_top1_score = mean(F.top1_score, 'omitnan');
S.timestamp = string(datestr(now, 'yyyy-mm-dd HH:MM:SS'));

z0 = 8.0;
z1 = 13.0;
mz = F.timestamp_s >= z0 & F.timestamp_s <= z1;
Z = table();
Z.sequence_id = string(seq_id);
Z.window_start_s = z0;
Z.window_end_s = z1;
Z.n_frames = sum(mz);
if any(mz)
    Z.truth_in_top15_ratio = mean(F.truth_in_top15_tol8(mz));
    Z.truth_missing_ratio = mean(~F.truth_in_top15_tol8(mz));
    Z.truth_rank_mean_when_present = mean(F.truth_rank(mz & F.truth_in_top15_tol8), 'omitnan');
    Z.truth_rank_median_when_present = median(F.truth_rank(mz & F.truth_in_top15_tol8), 'omitnan');
    Z.top1_hit_tol_ratio = mean(F.top1_err_deg(mz) <= tol_deg, 'omitnan');
    Z.mean_truth_score_when_present = mean(F.truth_score(mz & F.truth_in_top15_tol8), 'omitnan');
    Z.mean_top1_score = mean(F.top1_score(mz), 'omitnan');
else
    Z.truth_in_top15_ratio = NaN;
    Z.truth_missing_ratio = NaN;
    Z.truth_rank_mean_when_present = NaN;
    Z.truth_rank_median_when_present = NaN;
    Z.top1_hit_tol_ratio = NaN;
    Z.mean_truth_score_when_present = NaN;
    Z.mean_top1_score = NaN;
end
Z.timestamp = string(datestr(now, 'yyyy-mm-dd HH:MM:SS'));

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics', 'candidate_availability');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
out_f = fullfile(out_dir, 'recording2_truth_candidate_frames.csv');
out_s = fullfile(out_dir, 'recording2_truth_candidate_summary.csv');
out_z = fullfile(out_dir, 'recording2_truth_candidate_summary_zoom_8_13s.csv');
writetable(F, out_f);
writetable(S, out_s);
writetable(Z, out_z);

disp(S);
disp(Z);
fprintf('Saved: %s\n', out_f);
fprintf('Saved: %s\n', out_s);
fprintf('Saved: %s\n', out_z);
end

function y = wrap_to_180_local(x)
y = mod(x + 180, 360) - 180;
end

function m = max_run_length_local(mask)
if isempty(mask)
    m = 0;
    return;
end
d = diff([false; mask(:); false]);
st = find(d == 1);
ed = find(d == -1) - 1;
if isempty(st)
    m = 0;
else
    m = max(ed - st + 1);
end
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
