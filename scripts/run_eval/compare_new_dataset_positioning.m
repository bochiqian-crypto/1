function compare_new_dataset_positioning()
% compare_new_dataset_positioning
% Compare localization behavior on:
% D:\shuju\组会汇报\资料

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'frontend'));
addpath(fullfile(root_dir, 'configs', 'tracker'));

data_dir = fullfile('D:\', 'shuju', '组会汇报', '资料');
if exist(data_dir, 'dir') ~= 7
    error('Data directory not found: %s', data_dir);
end

audio_files = { ...
    'soundarraych0-31-3m.wav', ...
    'soundarraych32-63-3m.wav', ...
    'soundarraych64-95-3m.wav', ...
    'soundarraych96-127-3m.wav'};

audio_all = [];
fs = [];
for i = 1:numel(audio_files)
    p = fullfile(data_dir, audio_files{i});
    if exist(p, 'file') ~= 2
        error('Missing audio file: %s', p);
    end
    [x, fs_i] = audioread(p);
    if isempty(fs), fs = fs_i; end
    if fs_i ~= fs
        error('Sample rate mismatch on %s', p);
    end
    audio_all = [audio_all, x]; %#ok<AGROW>
end

S = load(fullfile(data_dir, 'p_mic_new.mat'));
fns = fieldnames(S);
p_mic = S.(fns{1});
if size(p_mic, 1) ~= 2
    error('Expected p_mic to be 2xM, got %dx%d', size(p_mic,1), size(p_mic,2));
end
M = size(p_mic, 2);
if size(audio_all, 2) ~= M
    warning('Audio channel count (%d) ~= mic count in MAT (%d). Using min.', size(audio_all,2), M);
    m_use = min(size(audio_all,2), M);
    audio_all = audio_all(:, 1:m_use);
    p_mic = p_mic(:, 1:m_use);
    M = m_use;
end

% Use 3D positions (planar array), convert mm->m.
mic_pos = [p_mic(1,:).'/1000, p_mic(2,:).'/1000, zeros(M,1)];

cfg0 = srp_default();
cfg0.frame_len = 1024;
cfg0.hop_len = 512;
cfg0.freq_low = 20000;
cfg0.freq_high = 35000;
cfg0.az_grid_deg = 30:1:120;
cfg0.el_grid_deg = 0;
cfg0.topK_candidates = 5;
cfg0.cand_min_sep_deg = 3;
cfg0.use_mics = 1:2:M; % speedup while retaining array aperture
cfg0.pair_mode = 'allpairs';
cfg0.frame_stride = 1;

N = size(audio_all, 1);
hop = cfg0.hop_len;
L = cfg0.frame_len;
n_frames = floor((N - L) / hop) + 1;
tsec = ((0:n_frames-1).' * hop + (L/2)) / fs;
[gt_ok, gt_deg] = load_gt_azimuth_local(data_dir, tsec);

methods = { ...
    struct('tag', 'srp_phat',     'cfg', set_fields_local(cfg0, struct('phat_beta', 1.0, 'use_mcc_phat', false, 'use_ss_music', false))), ...
    struct('tag', 'mcc_srp',      'cfg', set_fields_local(cfg0, struct('phat_beta', 0.7, 'use_mcc_phat', true,  'use_ss_music', false))), ...
    struct('tag', 'ss_music',     'cfg', set_fields_local(cfg0, struct('use_ss_music', true, 'use_mcc_phat', false, 'phat_beta', 1.0))), ...
    struct('tag', 'mcc_pf_track', 'cfg', set_fields_local(cfg0, struct('phat_beta', 0.7, 'use_mcc_phat', true,  'use_ss_music', false))) ...
    };

all_results = struct();
for mi = 1:numel(methods)
    method = methods{mi};
    az = nan(n_frames, 1);
    conf = nan(n_frames, 1);
    tracker_state = struct();
    fprintf('Running %s on %d frames...\n', method.tag, n_frames);
    for k = 1:n_frames
        i1 = (k-1)*hop + 1;
        i2 = i1 + L - 1;
        frame = audio_all(i1:i2, :);
        [az_k, ~, conf_k] = estimate_doa_srp_locata(frame, fs, mic_pos, method.cfg, tracker_state);
        az(k) = az_k;
        conf(k) = conf_k;
    end

    if strcmp(method.tag, 'mcc_pf_track')
        pf_cfg = pf_default();
        pf_cfg.dt = hop / fs;
        state = init_pf_state_local(az, pf_cfg);
        az_pf = nan(size(az));
        neff = nan(size(az));
        for k = 1:numel(az)
            obs = struct();
            if isfinite(az(k))
                obs.cand_az = az(k);
                obs.cand_score = conf(k);
            else
                obs.cand_az = [];
                obs.cand_score = [];
            end
            state = particle_filter_update(state, obs, pf_cfg);
            az_pf(k) = state.x(1);
            neff(k) = state.neff;
        end
        az = az_pf;
        conf = neff; % for tracking diagnostics
    end

    all_results.(method.tag).az = az;
    all_results.(method.tag).conf = conf;
end

out_dir = fullfile(root_dir, 'results', 'new_dataset_compare');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

% Plot trajectory comparison.
fig = figure('Visible', 'off', 'Position', [80, 80, 1500, 760]);
tiledlayout(2,1, 'Padding', 'compact', 'TileSpacing', 'compact');
nexttile;
hold on;
if gt_ok
    plot(tsec, gt_deg, '-', 'LineWidth', 1.6, 'Color', [0 0 0], 'DisplayName', 'GT');
end
plot_track_local(tsec, all_results.srp_phat.az, [0.10 0.35 0.85], 'SRP-PHAT');
plot_track_local(tsec, all_results.mcc_srp.az, [0.10 0.65 0.25], 'MCC-SRP');
plot_track_local(tsec, all_results.ss_music.az, [0.85 0.25 0.10], 'SS-MUSIC');
plot_track_local(tsec, all_results.mcc_pf_track.az, [0.55 0.20 0.85], 'MCC+PF(Your)');
grid on;
xlabel('Time (s)');
ylabel('Azimuth (deg)');
if gt_ok
    title('New Dataset Positioning Tracks (with GT)');
else
    title('New Dataset Positioning Tracks');
end
legend('Location', 'best');

nexttile;
hold on;
if gt_ok
    plot_abs_err_local(tsec, all_results.srp_phat.az, gt_deg, [0.10 0.35 0.85], 'SRP-PHAT |err|');
    plot_abs_err_local(tsec, all_results.mcc_srp.az, gt_deg, [0.10 0.65 0.25], 'MCC-SRP |err|');
    plot_abs_err_local(tsec, all_results.ss_music.az, gt_deg, [0.85 0.25 0.10], 'SS-MUSIC |err|');
    plot_abs_err_local(tsec, all_results.mcc_pf_track.az, gt_deg, [0.55 0.20 0.85], 'MCC+PF(Your) |err|');
    ylabel('Absolute Error (deg)');
    title('Absolute DOA Error');
else
    plot_diff_local(tsec, all_results.srp_phat.az, [0.10 0.35 0.85], 'SRP-PHAT');
    plot_diff_local(tsec, all_results.mcc_srp.az, [0.10 0.65 0.25], 'MCC-SRP');
    plot_diff_local(tsec, all_results.ss_music.az, [0.85 0.25 0.10], 'SS-MUSIC');
    plot_diff_local(tsec, all_results.mcc_pf_track.az, [0.55 0.20 0.85], 'MCC+PF(Your)');
    ylabel('|Delta Azimuth| (deg/frame)');
    title('Frame-to-frame Jitter');
end
grid on;
xlabel('Time (s)');
legend('Location', 'best');

saveas(fig, fullfile(out_dir, 'new_data_algorithm_compare.png'));
saveas(fig, fullfile(out_dir, 'new_data_algorithm_compare.fig'));
close(fig);

% Summary table (with/without GT): stability/jitter indicators (+error if GT exists).
rows = {};
tags = fieldnames(all_results);
for i = 1:numel(tags)
    tag = tags{i};
    az = all_results.(tag).az;
    az_deg = wrap_to_180_local(rad2deg(az));
    valid = isfinite(az_deg);
    da = abs(wrap_to_180_local(diff(az_deg)));
    da = da(isfinite(da));
    if gt_ok
        [mae_deg, rmse_deg] = compute_err_local(az_deg, gt_deg);
    else
        mae_deg = NaN;
        rmse_deg = NaN;
    end
    rows(i, :) = { ...
        string(tag), ...
        mean(valid), ...
        circ_std_deg_local(deg2rad(az_deg(valid))), ...
        median(da, 'omitnan'), ...
        prctile(da, 90), ...
        mean(all_results.(tag).conf(valid), 'omitnan'), ...
        mae_deg, ...
        rmse_deg};
end
T = cell2table(rows, 'VariableNames', ...
    {'method','valid_ratio','circular_std_deg','median_jitter_deg','p90_jitter_deg','mean_conf_or_neff','mae_deg','rmse_deg'});
writetable(T, fullfile(out_dir, 'new_data_algorithm_compare_summary.csv'));

disp(T);
fprintf('Saved figure: %s\n', fullfile(out_dir, 'new_data_algorithm_compare.png'));
fprintf('Saved summary: %s\n', fullfile(out_dir, 'new_data_algorithm_compare_summary.csv'));
end

function [ok, gt_deg] = load_gt_azimuth_local(data_dir, tsec)
ok = false;
gt_deg = nan(size(tsec));

% Supported files:
% 1) gt_azimuth.csv with columns: time_s, azimuth_deg
% 2) gt_azimuth_deg.txt with one angle per line (same frame count)
csv_file = fullfile(data_dir, 'gt_azimuth.csv');
txt_file = fullfile(data_dir, 'gt_azimuth_deg.txt');

if exist(csv_file, 'file') == 2
    Tc = readtable(csv_file);
    vn = lower(string(Tc.Properties.VariableNames));
    it = find(vn == "time_s", 1);
    ia = find(vn == "azimuth_deg", 1);
    if ~isempty(it) && ~isempty(ia)
        t = Tc{:, it};
        a = Tc{:, ia};
        gt_deg = interp1(t, a, tsec, 'linear', 'extrap');
        gt_deg = wrap_to_180_local(gt_deg);
        ok = true;
        return;
    end
end

if exist(txt_file, 'file') == 2
    a = readmatrix(txt_file);
    a = a(:);
    n = min(numel(a), numel(tsec));
    gt_deg(1:n) = a(1:n);
    gt_deg = wrap_to_180_local(gt_deg);
    ok = true;
end
end

function cfg = set_fields_local(cfg, s)
f = fieldnames(s);
for i = 1:numel(f)
    cfg.(f{i}) = s.(f{i});
end
end

function state = init_pf_state_local(az, pf_cfg)
valid_idx = find(isfinite(az), 1, 'first');
if isempty(valid_idx)
    state = struct('particles_az', zeros(pf_cfg.pf_num_particles,1), ...
                   'particles_v', zeros(pf_cfg.pf_num_particles,1), ...
                   'w', ones(pf_cfg.pf_num_particles,1)/pf_cfg.pf_num_particles, ...
                   'x', [0;0], ...
                   'neff', pf_cfg.pf_num_particles);
    return;
end
Np = pf_cfg.pf_num_particles;
az0 = az(valid_idx);
state = struct();
state.particles_az = wrap_to_pi_local(az0 + deg2rad(8) * randn(Np, 1));
state.particles_v = deg2rad(3) * randn(Np, 1);
state.w = ones(Np, 1) / Np;
state.x = [az0; 0];
state.neff = Np;
end

function y = wrap_to_180_local(x)
y = mod(x + 180, 360) - 180;
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2*pi) - pi;
end

function sdeg = circ_std_deg_local(a)
if isempty(a)
    sdeg = NaN;
    return;
end
R = abs(mean(exp(1j * a)));
sdeg = rad2deg(sqrt(max(0, -2 * log(max(R, 1e-12)))));
end

function plot_track_local(tsec, az, color, label_txt)
az_deg = wrap_to_180_local(rad2deg(az));
valid = isfinite(az_deg);
plot(tsec(valid), az_deg(valid), '-', 'LineWidth', 1.0, 'Color', color, 'DisplayName', label_txt);
end

function plot_diff_local(tsec, az, color, label_txt)
az_deg = wrap_to_180_local(rad2deg(az));
d = abs(wrap_to_180_local(diff(az_deg)));
t2 = tsec(2:end);
valid = isfinite(d);
plot(t2(valid), d(valid), '-', 'LineWidth', 1.0, 'Color', color, 'DisplayName', label_txt);
end

function plot_abs_err_local(tsec, az, gt_deg, color, label_txt)
az_deg = wrap_to_180_local(rad2deg(az));
e = abs(wrap_to_180_local(az_deg - gt_deg));
valid = isfinite(e);
plot(tsec(valid), e(valid), '-', 'LineWidth', 1.0, 'Color', color, 'DisplayName', label_txt);
end

function [mae_deg, rmse_deg] = compute_err_local(az_deg, gt_deg)
e = wrap_to_180_local(az_deg - gt_deg);
valid = isfinite(e);
if ~any(valid)
    mae_deg = NaN;
    rmse_deg = NaN;
    return;
end
ev = e(valid);
mae_deg = mean(abs(ev));
rmse_deg = sqrt(mean(ev.^2));
end
