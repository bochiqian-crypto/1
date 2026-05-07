function xray_recording2_at_time(target_time_s)
% xray_recording2_at_time
% Single-frame "X-ray" for recording2 around target time.
% Produces raw SRP az profile and full-grid coherence az profile.

if nargin < 1 || isempty(target_time_s)
    target_time_s = 10.0;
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
cfg.freq_low = 200;
cfg.freq_high = 3000;
cfg.phat_beta = 0.7;
cfg.frame_stride = 1;
cfg.topK_candidates = 90;
cfg.subband_edges_hz = [200 1000; 1000 2000; 2000 3000];
cfg.subband_consistency_lambda = 0.35;

index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), 'recording2_dicit'), :);
if isempty(T)
    error('recording2_dicit not found in sequence index.');
end
seq = load_sequence(char(T.prepared_file(1)));
seq_id = char(T.sequence_id(1));

vad = load_vad_source_local(seq);
[~, k0] = min(abs(seq.timestamps - target_time_s));
k_candidates = max(1, k0-80):min(numel(seq.timestamps), k0+80);
k = k0;
best_dt = inf;
for kk = k_candidates
    if ~is_voiced_local(seq, vad, kk)
        continue;
    end
    dt = abs(seq.timestamps(kk) - target_time_s);
    if dt < best_dt
        best_dt = dt;
        k = kk;
    end
end

frame = get_frame_slice(seq, k, cfg);
mic_xyz = squeeze(seq.mic_xyz_all(k, :, :));
[raw_spec, coh_spec, az_deg, el_deg] = compute_specs_local(frame.audio, seq.fs, mic_xyz, cfg);

raw_az = max(raw_spec, [], 2);
coh_az = max(coh_spec, [], 2);
gt_az = wrap_to_180_local(rad2deg(seq.gt.azimuth(k)));

[v60_raw, i60] = nearest_val_local(az_deg, raw_az, 60);
[v90_raw, i90] = nearest_val_local(az_deg, raw_az, 90);
[vgt_raw, igt] = nearest_val_local(az_deg, raw_az, gt_az);
[v60_coh, ~] = nearest_val_local(az_deg, coh_az, 60);
[v90_coh, ~] = nearest_val_local(az_deg, coh_az, 90);
[vgt_coh, ~] = nearest_val_local(az_deg, coh_az, gt_az);

[pk_raw, pki_raw] = max(raw_az);
[pk_coh, pki_coh] = max(coh_az);

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics', 'xray');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

f = figure('Visible', 'off', 'Position', [100 90 1300 780]);
tiledlayout(2,1, 'Padding', 'compact', 'TileSpacing', 'compact');
nexttile;
plot(az_deg, raw_az, 'LineWidth', 1.3);
hold on;
xline(60, 'r--', '60 deg', 'LineWidth', 1.2);
xline(90, 'k--', '90 deg', 'LineWidth', 1.2);
xline(gt_az, 'b--', sprintf('GT %.1f deg', gt_az), 'LineWidth', 1.2);
scatter(az_deg(i60), v60_raw, 26, 'r', 'filled');
scatter(az_deg(i90), v90_raw, 26, 'k', 'filled');
scatter(az_deg(igt), vgt_raw, 26, 'b', 'filled');
title(sprintf('%s @ t=%.3fs (frame=%d): Raw SRP az-profile', seq_id, seq.timestamps(k), k), 'Interpreter', 'none');
xlabel('Azimuth (deg)');
ylabel('Raw SRP profile');
grid on;

nexttile;
plot(az_deg, coh_az, 'Color', [0.85 0.33 0.10], 'LineWidth', 1.3);
hold on;
xline(60, 'r--', '60 deg', 'LineWidth', 1.2);
xline(90, 'k--', '90 deg', 'LineWidth', 1.2);
xline(gt_az, 'b--', sprintf('GT %.1f deg', gt_az), 'LineWidth', 1.2);
title(sprintf('%s @ t=%.3fs: Full-grid coherence az-profile', seq_id, seq.timestamps(k)), 'Interpreter', 'none');
xlabel('Azimuth (deg)');
ylabel('Coherence-weighted profile');
grid on;

png_file = fullfile(out_dir, 'recording2_xray_t10s_profiles.png');
saveas(f, png_file);
close(f);

R = table();
R.sequence_id = string(seq_id);
R.timestamp_s = seq.timestamps(k);
R.frame_idx = k;
R.gt_az_deg = gt_az;
R.raw_at_60 = v60_raw;
R.raw_at_90 = v90_raw;
R.raw_at_gt = vgt_raw;
R.raw_peak = pk_raw;
R.raw_peak_az = az_deg(pki_raw);
R.raw_ratio_60_over_90 = v60_raw / max(v90_raw, 1e-12);
R.coh_at_60 = v60_coh;
R.coh_at_90 = v90_coh;
R.coh_at_gt = vgt_coh;
R.coh_peak = pk_coh;
R.coh_peak_az = az_deg(pki_coh);
R.coh_ratio_60_over_90 = v60_coh / max(v90_coh, 1e-12);
R.timestamp = string(datestr(now, 'yyyy-mm-dd HH:MM:SS'));

csv_file = fullfile(out_dir, 'recording2_xray_t10s_summary.csv');
writetable(R, csv_file);

disp(R);
fprintf('Saved: %s\n', png_file);
fprintf('Saved: %s\n', csv_file);
end

function tf = is_voiced_local(seq, vad, k)
if isempty(vad)
    tf = true;
    return;
end
sample_idx = round(seq.timestamps_audio(k) * seq.fs) + 1;
sample_idx = max(1, min(numel(vad), sample_idx));
tf = vad(sample_idx) > 0;
end

function [spec, coh_spec, az_deg, el_deg] = compute_specs_local(seg, fs, mic_pos, cfg)
c = cfg.c;
use_mics = cfg.use_mics(:).';
use_mics = use_mics(use_mics >= 1 & use_mics <= size(seg, 2));
if isempty(use_mics), use_mics = 1:size(seg, 2); end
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
pairs = build_pairs_local(M, cfg.pair_mode);
P = size(pairs, 1);
pair_w = ones(P,1);

gcc = zeros(2*maxlag+1, P);
for p = 1:P
    i = pairs(p,1);
    j = pairs(p,2);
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
        u = [ce*cos(az); ce*sin(az); se];
        s = 0;
        for p = 1:P
            i = pairs(p,1);
            j = pairs(p,2);
            dt = -((r(:, i) - r(:, j)).' * u) / c;
            lag = round(dt * fs);
            if lag < -maxlag || lag > maxlag
                continue;
            end
            s = s + gcc(lag + maxlag + 1, p);
        end
        spec(ia, ie) = s;
    end
end

coh_spec = compute_full_coherence_local(spec, az_grid, el_grid, X, fs, r, pairs, pair_w, cfg, maxlag, c);
end

function coh_spec = compute_full_coherence_local(spec, az_grid, el_grid, X, fs, r, pairs, pair_w, cfg, maxlag, c)
bands = cfg.subband_edges_hz;
Nb = size(bands, 1);
coh_spec = spec;
if Nb < 2, return; end

Nfft = size(X, 1);
f = (0:Nfft-1).' * (fs / Nfft);
P = size(pairs, 1);
Na = numel(az_grid);
Ne = numel(el_grid);
Bspec = zeros(Na, Ne, Nb);

for b = 1:Nb
    mask = (f >= bands(b,1)) & (f <= bands(b,2));
    mask(1) = false;
    gcc = zeros(2*maxlag+1, P);
    for p = 1:P
        i = pairs(p,1);
        j = pairs(p,2);
        Gij = X(:, i) .* conj(X(:, j));
        beta = cfg.phat_beta;
        Gij = Gij ./ max(abs(Gij) .^ beta, 1e-12);
        Gij(~mask) = 0;
        cc = real(ifft(Gij, Nfft));
        cc = [cc(end-maxlag+1:end); cc(1:maxlag+1)];
        gcc(:, p) = pair_w(p) * cc;
    end
    for ie = 1:Ne
        el = el_grid(ie);
        ce = cos(el);
        se = sin(el);
        for ia = 1:Na
            az = az_grid(ia);
            u = [ce*cos(az); ce*sin(az); se];
            s = 0;
            for p = 1:P
                i = pairs(p,1);
                j = pairs(p,2);
                dt = -((r(:, i) - r(:, j)).' * u) / c;
                lag = round(dt * fs);
                if lag < -maxlag || lag > maxlag
                    continue;
                end
                s = s + gcc(lag + maxlag + 1, p);
            end
            Bspec(ia, ie, b) = s;
        end
    end
end

lambda = cfg.subband_consistency_lambda;
for ie = 1:Ne
    for ia = 1:Na
        v = squeeze(Bspec(ia, ie, :)).';
        v = v - min(v);
        if max(v) > 0
            v = v / max(v);
        end
        coh_spec(ia, ie) = spec(ia, ie) * exp(-lambda * std(v));
    end
end
end

function pairs = build_pairs_local(M, pair_mode)
pairs = zeros(0,2);
mode = lower(string(pair_mode));
if mode == "allpairs"
    for i = 1:M
        for j = i+1:M
            pairs(end+1,:) = [i,j]; %#ok<AGROW>
        end
    end
else
    for j = 2:M
        pairs(end+1,:) = [1,j]; %#ok<AGROW>
    end
end
end

function [v, idx] = nearest_val_local(xgrid, y, x)
[~, idx] = min(abs(xgrid - x));
v = y(idx);
end

function y = wrap_to_180_local(x)
y = mod(x + 180, 360) - 180;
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
