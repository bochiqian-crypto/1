function analyze_true_false_peaks(top_n, az_tol_deg)
% analyze_true_false_peaks
% Quantify true-vs-false SRP peaks on LOCATA task3/dicit.
%
% True peak definition (azimuth-centric):
% - Detect local peaks in SRP spectrum per voiced frame.
% - Sort peaks by SRP value descending.
% - Find peak closest to GT azimuth.
% - If its azimuth error <= az_tol_deg, treat as "true peak" for the frame.
%
% Outputs:
% - true_false_peak_summary.csv
% - true_false_peak_frame_stats.csv
% - <seq>_topN_representative.csv (per sequence)

if nargin < 1 || isempty(top_n)
    top_n = 10;
end
if nargin < 2 || isempty(az_tol_deg)
    az_tol_deg = 8;
end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
repo_root = fileparts(root_dir);
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));
addpath(fullfile(root_dir, 'configs', 'frontend'));
addpath(repo_root);

data_cfg = locata_main();
cfg = srp_default();
cfg.phat_beta = 0.7;
cfg.frame_stride = 1;

index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics', 'peak_truth_analysis');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

rows_seq = cell(height(T), 15);
rows_frame = {};
rf = 0;

for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    seq_id = char(T.sequence_id(i));
    fprintf('Analyzing true/false peaks on %s\n', seq_id);

    vad = load_vad_source_local(seq);
    step_idx = 1:max(1, cfg.frame_stride):numel(seq.timestamps);

    total_peaks = 0;
    n_voiced = 0;
    n_true_frame = 0;
    rank_true = nan(numel(step_idx), 1);
    top1_err = nan(numel(step_idx), 1);
    n_peaks_f = nan(numel(step_idx), 1);

    rep_table = [];
    rep_score = inf;
    rep_frame_k = NaN;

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

        n_voiced = n_voiced + 1;
        frame = get_frame_slice(seq, k, cfg);
        mic_xyz = squeeze(seq.mic_xyz_all(k, :, :));
        [spec, az_deg, el_deg] = compute_srp_spec_local(frame.audio, seq.fs, mic_xyz, cfg);
        [pk_ia, pk_ie, pk_val] = detect_local_peaks_local(spec);

        if isempty(pk_ia)
            % fallback to global max
            [vmax, idx] = max(spec(:));
            [ia, ie] = ind2sub(size(spec), idx);
            pk_ia = ia;
            pk_ie = ie;
            pk_val = vmax;
        end

        [pk_val_s, ord] = sort(pk_val(:), 'descend');
        pk_ia = pk_ia(ord);
        pk_ie = pk_ie(ord);
        pk_az = az_deg(pk_ia(:));
        pk_el = el_deg(pk_ie(:));
        pk_az = wrap_to_180_local(cfg.az_sign * pk_az + rad2deg(cfg.az_bias_rad));
        gt_az = rad2deg(seq.gt.azimuth(k));
        gt_el = rad2deg(seq.gt.elevation(k));

        az_err = abs(wrap_to_180_local(pk_az - gt_az));
        [min_err, min_idx] = min(az_err);

        rk = min_idx;
        if min_err <= az_tol_deg
            n_true_frame = n_true_frame + 1;
        else
            rk = NaN;
        end
        rank_true(kk) = rk;
        top1_err(kk) = az_err(1);
        n_peaks_f(kk) = numel(pk_val_s);
        total_peaks = total_peaks + numel(pk_val_s);

        rf = rf + 1;
        rows_frame{rf,1} = string(seq_id); %#ok<AGROW>
        rows_frame{rf,2} = k; %#ok<AGROW>
        rows_frame{rf,3} = seq.timestamps(k); %#ok<AGROW>
        rows_frame{rf,4} = numel(pk_val_s); %#ok<AGROW>
        rows_frame{rf,5} = gt_az; %#ok<AGROW>
        rows_frame{rf,6} = gt_el; %#ok<AGROW>
        rows_frame{rf,7} = az_err(1); %#ok<AGROW>
        rows_frame{rf,8} = rk; %#ok<AGROW>

        % Representative frame: closest to median peak count and valid true peak if possible.
        score_rep = abs(numel(pk_val_s) - median(n_peaks_f(isfinite(n_peaks_f)), 'omitnan'));
        if isfinite(rk)
            score_rep = score_rep - 0.25;
        end
        if score_rep < rep_score
            rep_score = score_rep;
            rep_frame_k = k;
            mN = min(top_n, numel(pk_val_s));
            is_true = false(mN, 1);
            if isfinite(rk) && rk <= mN
                is_true(rk) = true;
            end
            rep_table = table(reshape((1:mN), [], 1), ...
                reshape(pk_az(1:mN), [], 1), ...
                reshape(pk_el(1:mN), [], 1), ...
                reshape(pk_val_s(1:mN), [], 1), ...
                reshape(az_err(1:mN), [], 1), ...
                reshape(is_true(1:mN), [], 1), ...
                'VariableNames', {'rank','az_deg','el_deg','peak_value','az_err_to_gt_deg','is_true_peak'});
        end
    end

    false_peaks = total_peaks - n_true_frame;
    hit1 = mean(rank_true == 1, 'omitnan');
    hit3 = mean(rank_true <= 3, 'omitnan');
    hit5 = mean(rank_true <= 5, 'omitnan');
    hitN = mean(rank_true <= top_n, 'omitnan');
    med_rank = median(rank_true, 'omitnan');

    rows_seq{i,1} = string(seq_id);
    rows_seq{i,2} = n_voiced;
    rows_seq{i,3} = total_peaks;
    rows_seq{i,4} = n_true_frame;
    rows_seq{i,5} = false_peaks;
    rows_seq{i,6} = mean(n_peaks_f, 'omitnan');
    rows_seq{i,7} = median(n_peaks_f, 'omitnan');
    rows_seq{i,8} = mean(rank_true, 'omitnan');
    rows_seq{i,9} = med_rank;
    rows_seq{i,10} = hit1;
    rows_seq{i,11} = hit3;
    rows_seq{i,12} = hit5;
    rows_seq{i,13} = hitN;
    rows_seq{i,14} = mean(top1_err, 'omitnan');
    rows_seq{i,15} = rep_frame_k;

    if ~isempty(rep_table)
        rep_file = fullfile(out_dir, [seq_id '_top' num2str(top_n) '_representative.csv']);
        writetable(rep_table, rep_file);
    end
end

Ts = cell2table(rows_seq, 'VariableNames', ...
    {'sequence_id','n_voiced_frames','total_detected_peaks','true_peaks','false_peaks', ...
     'mean_peaks_per_frame','median_peaks_per_frame','mean_true_rank','median_true_rank', ...
     'hit_at_1','hit_at_3','hit_at_5','hit_at_N','mean_top1_az_err_deg','representative_frame_idx'});
Ts = Ts(~cellfun(@isempty, Ts.sequence_id), :);
writetable(Ts, fullfile(out_dir, 'true_false_peak_summary.csv'));

if ~isempty(rows_frame)
    Tf = cell2table(rows_frame, 'VariableNames', ...
        {'sequence_id','frame_idx','timestamp_s','n_peaks','gt_az_deg','gt_el_deg','top1_az_err_deg','true_peak_rank'});
    writetable(Tf, fullfile(out_dir, 'true_false_peak_frame_stats.csv'));
end

disp(Ts);
fprintf('Saved to: %s\n', out_dir);
end

function [spec, az_deg, el_deg] = compute_srp_spec_local(seg, fs, mic_pos, cfg)
c = cfg.c;
use_mics = cfg.use_mics(:).';
use_mics = use_mics(use_mics >= 1 & use_mics <= size(seg, 2));
if isempty(use_mics)
    use_mics = 1:size(seg, 2);
end
seg = seg(:, use_mics);
r = mic_pos(use_mics, :).';
M = size(seg, 2);
N = size(seg, 1);

Nfft = 2 ^ nextpow2(N);
X = fft(seg, Nfft, 1);
f = (0:Nfft-1).' * (fs / Nfft);
fmask = (f >= cfg.freq_low) & (f <= cfg.freq_high);
fmask(1) = false;

max_d = 0;
for i = 1:M
    for j = i+1:M
        max_d = max(max_d, norm(r(:, i) - r(:, j)));
    end
end
maxlag = ceil((max_d / c) * fs) + 2;
Ng = 2 * maxlag + 1;

pairs = build_pairs_local(M, cfg.pair_mode);
P = size(pairs, 1);
gcc = zeros(Ng, P);
for p = 1:P
    i = pairs(p, 1);
    j = pairs(p, 2);
    Gij = X(:, i) .* conj(X(:, j));
    beta = cfg.phat_beta;
    Gij = Gij ./ max(abs(Gij) .^ beta, 1e-12);
    Gij(~fmask) = 0;
    cc = real(ifft(Gij, Nfft));
    cc = [cc(end-maxlag+1:end); cc(1:maxlag+1)];
    gcc(:, p) = cc;
end

az_deg = cfg.az_grid_deg(:).';
el_deg = cfg.el_grid_deg(:).';
az_grid = deg2rad(az_deg);
el_grid = deg2rad(el_deg);
spec = zeros(numel(az_grid), numel(el_grid));
for ie = 1:numel(el_grid)
    el = el_grid(ie);
    ce = cos(el);
    se = sin(el);
    for ia = 1:numel(az_grid)
        az = az_grid(ia);
        u = [ce * cos(az); ce * sin(az); se];
        s = 0;
        for p = 1:P
            i = pairs(p, 1);
            j = pairs(p, 2);
            dt = -((r(:, i) - r(:, j)).' * u) / c;
            lag = round(dt * fs);
            if lag < -maxlag || lag > maxlag
                continue;
            end
            idx = lag + maxlag + 1;
            s = s + gcc(idx, p);
        end
        spec(ia, ie) = s;
    end
end
end

function pairs = build_pairs_local(M, pair_mode)
pairs = zeros(0, 2);
mode = lower(string(pair_mode));
if mode == "allpairs"
    for i = 1:M
        for j = i+1:M
            pairs(end+1, :) = [i, j]; %#ok<AGROW>
        end
    end
else
    for j = 2:M
        pairs(end+1, :) = [1, j]; %#ok<AGROW>
    end
end
end

function [pk_ia, pk_ie, pk_val] = detect_local_peaks_local(spec)
v = spec;
v = v - min(v(:));
if max(v(:)) <= 0
    pk_ia = [];
    pk_ie = [];
    pk_val = [];
    return;
end
vn = v / max(v(:));
thr = 0.55;
[Na, Ne] = size(vn);
pk = false(Na, Ne);

for ie = 1:Ne
    for ia = 1:Na
        if vn(ia, ie) < thr
            continue;
        end
        is_pk = true;
        for de = -1:1
            je = ie + de;
            if je < 1 || je > Ne
                continue;
            end
            for da = -1:1
                if da == 0 && de == 0
                    continue;
                end
                ja = ia + da;
                if ja < 1
                    ja = Na;
                elseif ja > Na
                    ja = 1;
                end
                if vn(ja, je) > vn(ia, ie)
                    is_pk = false;
                    break;
                end
            end
            if ~is_pk
                break;
            end
        end
        pk(ia, ie) = is_pk;
    end
end

[pk_ia, pk_ie] = find(pk);
pk_val = spec(sub2ind(size(spec), pk_ia, pk_ie));
end

function a = wrap_to_180_local(a)
a = mod(a + 180, 360) - 180;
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
