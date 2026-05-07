function run_eval_128ch_folder(data_root, mic_mat_file)
% run_eval_128ch_folder
% Migrate current DOA pipeline to:
%   D:\shuju\组会汇报\数据128通道\数据128通道
%
% Auto-detects:
% - groups: 1组 / 2组
% - arrays: 阵列1 / 阵列2
% - 4 wav chunks (0-31,32-63,64-95,96-127)
% - angle label xlsx (prefer array folder, fallback group folder)
%
% Outputs:
% - results/new128_compare/*.png
% - results/new128_compare/summary_multi_method.csv

if nargin < 1 || isempty(data_root)
    data_root = 'D:\shuju\组会汇报\数据128通道\数据128通道';
end
if nargin < 2 || isempty(mic_mat_file)
    mic_mat_file = 'D:\shuju\组会汇报\资料\p_mic_new.mat';
end
if exist(data_root, 'dir') ~= 7
    error('Data root not found: %s', data_root);
end
if exist(mic_mat_file, 'file') ~= 2
    error('Mic geometry mat not found: %s', mic_mat_file);
end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'frontend'));

% Load 128-ch mic geometry (2xM expected, mm -> m)
M = load(mic_mat_file);
fn = fieldnames(M);
p_mic = M.(fn{1});
if size(p_mic,1) ~= 2
    error('Expected 2xM mic geometry in %s, got %dx%d', mic_mat_file, size(p_mic,1), size(p_mic,2));
end
mic_pos = [p_mic(1,:).'/1000, p_mic(2,:).'/1000, zeros(size(p_mic,2),1)];

cfg = srp_default();
cfg.frame_len = 1024;
cfg.hop_len = 1024; % critical: aligns with your angle rows (~900)
cfg.frame_stride = 1;
cfg.topK_candidates = 5;
cfg.cand_min_sep_deg = 3;
cfg.use_mics = 1:2:size(mic_pos,1); % speed-up, keep aperture
cfg.pair_mode = 'allpairs';
% Keep this consistent with your previous new-dataset script; adjust if needed.
cfg.freq_low = 20000;
cfg.freq_high = 35000;
cfg.az_grid_deg = 30:1:120;
cfg.el_grid_deg = 0;

methods = { ...
    struct('tag', 'srp_phat', 'set', struct('phat_beta', 1.0, 'use_mcc_phat', false, 'use_phase_coherence', false)), ...
    struct('tag', 'mcc_srp',  'set', struct('phat_beta', 0.7, 'use_mcc_phat', true,  'use_phase_coherence', false)), ...
    struct('tag', 'srp_phc',  'set', struct('phat_beta', 1.0, 'use_mcc_phat', false, 'use_phase_coherence', true, 'phase_coh_pair_power', 1.0)) ...
    };

out_dir = fullfile(root_dir, 'results', 'new128_compare');
if exist(out_dir, 'dir') ~= 7, mkdir(out_dir); end

groups = dir(data_root);
rows = {};
r = 0;

for gi = 1:numel(groups)
    gname = groups(gi).name;
    if ~groups(gi).isdir || startsWith(gname, '.'), continue; end
    gpath = fullfile(groups(gi).folder, gname);
    arrays = dir(fullfile(gpath, '阵列*'));
    for ai = 1:numel(arrays)
        if ~arrays(ai).isdir, continue; end
        apath = fullfile(arrays(ai).folder, arrays(ai).name);
        case_id = sprintf('%s_%s', gname, arrays(ai).name);
        fprintf('\n=== Running %s ===\n', case_id);

        [audio, fs, ok_audio] = load_128ch_audio_local(apath);
        if ~ok_audio
            warning('Skip %s due to missing audio chunks.', case_id);
            continue;
        end
        m_use = min(size(audio,2), size(mic_pos,1));
        audio = audio(:, 1:m_use);
        mic_use = mic_pos(1:m_use, :);

        [gt_az_deg, gt_el_deg, ok_gt, gt_file] = load_angle_label_local(apath, gpath); %#ok<ASGLU>
        if ok_gt
            fprintf('Label: %s (n=%d)\n', gt_file, numel(gt_az_deg));
        else
            fprintf('Label: not found\n');
        end

        % run each method
        tracks = struct();
        summary_case = [];
        for mi = 1:numel(methods)
            m = methods{mi};
            cfg_m = merge_struct_local(cfg, m.set);
            fprintf('  method=%s ...\n', m.tag);
            [az_deg, conf, tsec] = run_srp_track_local(audio, fs, mic_use, cfg_m);
            [mae, rmse, n_valid, map_name] = eval_with_mapping_local(az_deg, gt_az_deg, ok_gt);

            tracks.(m.tag).az_deg = az_deg;
            tracks.(m.tag).conf = conf;
            tracks.(m.tag).mae = mae;
            tracks.(m.tag).rmse = rmse;
            tracks.(m.tag).n_valid = n_valid;
            tracks.(m.tag).map_name = map_name;

            % save per-method mat
            out_mat = fullfile(out_dir, [case_id '_' m.tag '_result.mat']);
            save(out_mat, 'az_deg', 'conf', 'tsec', 'gt_az_deg', 'gt_el_deg', 'fs', 'cfg_m', 'case_id', 'map_name');

            r = r + 1;
            rows(r,:) = {string(case_id), string(gname), string(arrays(ai).name), string(m.tag), ...
                fs, size(audio,1), numel(az_deg), logical(ok_gt), ...
                mae, rmse, n_valid, string(map_name), string(''), string(out_mat)}; %#ok<AGROW>
            summary_case = [summary_case; mae]; %#ok<AGROW>
        end

        % save per-case comparison plot
        out_png = fullfile(out_dir, [case_id '_track_compare.png']);
        plot_case_compare_local(tsec, tracks, gt_az_deg, ok_gt, case_id, out_png);

        % attach figure path to all method rows of this case
        start_idx = r - numel(methods) + 1;
        for ri = start_idx:r
            rows{ri, 14} = string(out_png); %#ok<AGROW>
        end
    end
end

if isempty(rows)
    warning('No cases processed.');
    return;
end

T = cell2table(rows, 'VariableNames', { ...
    'case_id','group_id','array_id','method','fs','n_samples','n_frames_pred', ...
    'has_label','mae_deg','rmse_deg','n_valid','angle_mapping','figure_file','mat_file'});
summary_csv = fullfile(out_dir, 'summary_multi_method.csv');
writetable(T, summary_csv);

G = groupsummary(T, 'method', 'mean', {'mae_deg','rmse_deg'});
g_csv = fullfile(out_dir, 'summary_by_method.csv');
writetable(G, g_csv);

disp(T);
disp(G);
fprintf('\nSaved summary: %s\n', summary_csv);
fprintf('Saved by-method summary: %s\n', g_csv);
end

function [audio, fs, ok] = load_128ch_audio_local(array_dir)
ok = false;
audio = [];
fs = [];
parts = {'soundarraych0-31.wav','soundarraych32-63.wav','soundarraych64-95.wav','soundarraych96-127.wav'};
for i = 1:numel(parts)
    p = fullfile(array_dir, parts{i});
    if exist(p, 'file') ~= 2
        return;
    end
    [x, fs_i] = audioread(p);
    if isempty(fs), fs = fs_i; end
    if fs_i ~= fs
        error('Sample-rate mismatch: %s', p);
    end
    audio = [audio, x]; %#ok<AGROW>
end
ok = true;
end

function [az, el, ok, src] = load_angle_label_local(array_dir, group_dir)
ok = false;
az = [];
el = [];
src = '';

fa = dir(fullfile(array_dir, '*angle.xlsx'));
fa = fa(~startsWith({fa.name}, '~$'));
if ~isempty(fa)
    f = fullfile(fa(1).folder, fa(1).name);
    [az, el, ok] = read_angle_xlsx_local(f);
    src = f;
    return;
end

fg = dir(fullfile(group_dir, '*angle.xlsx'));
fg = fg(~startsWith({fg.name}, '~$'));
if ~isempty(fg)
    f = fullfile(fg(1).folder, fg(1).name);
    [az, el, ok] = read_angle_xlsx_local(f);
    src = f;
end
end

function [az, el, ok] = read_angle_xlsx_local(f)
ok = false;
az = [];
el = [];
try
    T = readtable(f);
    vn = lower(string(T.Properties.VariableNames));
    ia = find(contains(vn, "az"), 1);
    ie = find(contains(vn, "el"), 1);
    if isempty(ia) || isempty(ie)
        if width(T) >= 2
            ia = 1; ie = 2;
        else
            return;
        end
    end
    az = T{:, ia};
    el = T{:, ie};
    az = az(:); el = el(:);
    ok = true;
catch
    ok = false;
end
end

function [az_deg, conf, tsec] = run_srp_track_local(audio, fs, mic_pos, cfg)
L = cfg.frame_len;
H = cfg.hop_len;
N = size(audio,1);
n_frames = floor((N - L) / H) + 1;
tsec = ((0:n_frames-1).' * H + L/2) / fs;
az_deg = nan(n_frames,1);
conf = nan(n_frames,1);
st = struct();
for k = 1:n_frames
    i1 = (k-1)*H + 1;
    i2 = i1 + L - 1;
    frame = audio(i1:i2, :);
    [az, ~, c, ~, ~, ~, st] = estimate_doa_srp_locata(frame, fs, mic_pos, cfg, st); %#ok<ASGLU>
    az_deg(k) = rad2deg(az);
    conf(k) = c;
end
end

function out = merge_struct_local(base, extra)
out = base;
f = fieldnames(extra);
for i = 1:numel(f)
    out.(f{i}) = extra.(f{i});
end
end

function [mae, rmse, n_valid, map_name] = eval_with_mapping_local(pred_az_deg, gt_az_deg, ok_gt)
mae = NaN; rmse = NaN; n_valid = 0; map_name = "none";
if ~ok_gt || isempty(gt_az_deg), return; end
n = min(numel(pred_az_deg), numel(gt_az_deg));
p = pred_az_deg(1:n);
g = gt_az_deg(1:n);
v = isfinite(p) & isfinite(g);
if ~any(v), return; end
p = p(v); g = g(v);
n_valid = numel(p);

maps = { ...
    struct('name',"id",          'fn',@(x) wrap180_local(x)), ...
    struct('name',"neg",         'fn',@(x) wrap180_local(-x)), ...
    struct('name',"plus180",     'fn',@(x) wrap180_local(x+180)), ...
    struct('name',"neg_plus180", 'fn',@(x) wrap180_local(-x+180)) ...
    };
best_mae = inf; best_rmse = inf; best_name = "id";
for i = 1:numel(maps)
    pp = maps{i}.fn(p);
    e = abs(wrap180_local(pp - g));
    m = mean(e, 'omitnan');
    r = sqrt(mean(e.^2, 'omitnan'));
    if m < best_mae
        best_mae = m; best_rmse = r; best_name = maps{i}.name;
    end
end
mae = best_mae; rmse = best_rmse; map_name = best_name;
end

function plot_case_compare_local(tsec, tracks, gt_az_deg, ok_gt, case_id, out_png)
f = figure('Visible','off', 'Position', [80,80,1400,500]);
hold on;
plot(tsec, tracks.srp_phat.az_deg, '-', 'LineWidth', 1.1, 'Color', [0.10 0.35 0.85], 'DisplayName', sprintf('SRP-PHAT (%.2f)', tracks.srp_phat.mae));
plot(tsec, tracks.mcc_srp.az_deg,  '-', 'LineWidth', 1.1, 'Color', [0.10 0.65 0.25], 'DisplayName', sprintf('MCC-SRP (%.2f)', tracks.mcc_srp.mae));
plot(tsec, tracks.srp_phc.az_deg,  '-', 'LineWidth', 1.1, 'Color', [0.85 0.25 0.10], 'DisplayName', sprintf('SRP-PHC (%.2f)', tracks.srp_phc.mae));
if ok_gt && ~isempty(gt_az_deg)
    n = min(numel(tsec), numel(gt_az_deg));
    plot(tsec(1:n), gt_az_deg(1:n), '-', 'LineWidth', 1.2, 'Color', [0 0 0], 'DisplayName', 'GT');
    ttl = sprintf('%s | multi-method compare', case_id);
    legend('Location', 'best');
else
    ttl = sprintf('%s | no GT label', case_id);
    legend('Location', 'best');
end
grid on;
xlabel('Time (s)');
ylabel('Azimuth (deg)');
title(ttl, 'Interpreter', 'none');
saveas(f, out_png);
close(f);
end

function a = wrap180_local(a)
a = mod(a + 180, 360) - 180;
end
