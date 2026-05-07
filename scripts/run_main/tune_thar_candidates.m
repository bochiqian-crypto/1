function tune_thar_candidates(raw_tag, base_prefix, n_trials)
% tune_thar_candidates
% Optimization-style parameter search for THAR (history-adaptive candidate ranking).
%
% Objective combines:
%   - mean MAE
%   - jump-rate
%   - flip-rate
%   - recovery delay
%
% Usage:
%   tune_thar_candidates('nn_srp_e03_cand', 'e03cand_best_safe', 24)

if nargin < 1 || isempty(raw_tag), raw_tag = 'nn_srp_e03_cand'; end
if nargin < 2 || isempty(base_prefix), base_prefix = 'e03cand_best_safe'; end
if nargin < 3 || isempty(n_trials), n_trials = 24; end

rng(42);
this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));
addpath(fullfile(root_dir, 'scripts', 'run_main'));

% Metric thresholds for stability terms.
eval_cfg = struct();
eval_cfg.jump_deg = 25;
eval_cfg.flip_deg = 90;
eval_cfg.gt_quiet_deg = 12;
eval_cfg.recovery_good_err_deg = 10;
eval_cfg.recovery_horizon = 25;

weights = struct();
weights.obj_kf = 0.20;
weights.obj_pf = 0.30;
weights.obj_ad = 0.50;
weights.mae = 0.55;
weights.jump = 0.20;
weights.flip = 0.15;
weights.rec = 0.10;

base_m = evaluate_prefix_local(root_dir, base_prefix, eval_cfg);
fprintf('Baseline prefix: %s\n', base_prefix);
fprintf('  KF : MAE=%.4f Jump=%.4f Flip=%.4f Rec=%.4f\n', base_m.kf.mae, base_m.kf.jump_rate, base_m.kf.flip_rate, base_m.kf.rec_delay);
fprintf('  PF : MAE=%.4f Jump=%.4f Flip=%.4f Rec=%.4f\n', base_m.pf.mae, base_m.pf.jump_rate, base_m.pf.flip_rate, base_m.pf.rec_delay);
fprintf('  ADP: MAE=%.4f Jump=%.4f Flip=%.4f Rec=%.4f\n', base_m.ad.mae, base_m.ad.jump_rate, base_m.ad.flip_rate, base_m.ad.rec_delay);

rows = {};
best_obj = inf;
best_cfg = struct();
best_prefix = "";

for i = 1:n_trials
    cfg = sample_cfg_local();
    out_prefix = sprintf('thar_opt_%03d', i);
    fprintf('\n[%02d/%02d] Run %s\n', i, n_trials, out_prefix);
    run_tracking_from_candidates(raw_tag, out_prefix, cfg);

    m = evaluate_prefix_local(root_dir, out_prefix, eval_cfg);
    [obj_all, obj_kf, obj_pf, obj_ad] = objective_local(m, base_m, weights);
    rows(end+1, :) = { ... %#ok<AGROW>
        string(out_prefix), ...
        cfg.w_da, cfg.w_score, cfg.gate_deg, cfg.flip_deg, rad2deg(cfg.flip_penalty), ...
        cfg.history_window, cfg.jump_thresh_deg, cfg.alpha_stable, cfg.beta_stable, cfg.gamma_stable, ...
        cfg.burst_max_jumps, cfg.burst_reduce_factor, ...
        m.kf.mae, m.pf.mae, m.ad.mae, ...
        m.kf.jump_rate, m.pf.jump_rate, m.ad.jump_rate, ...
        m.kf.flip_rate, m.pf.flip_rate, m.ad.flip_rate, ...
        m.kf.rec_delay, m.pf.rec_delay, m.ad.rec_delay, ...
        obj_kf, obj_pf, obj_ad, obj_all ...
        };
    fprintf('  Obj=%.5f (KF=%.5f PF=%.5f AD=%.5f)\n', obj_all, obj_kf, obj_pf, obj_ad);

    if obj_all < best_obj
        best_obj = obj_all;
        best_cfg = cfg;
        best_prefix = string(out_prefix);
    end
end

T = cell2table(rows, 'VariableNames', ...
    {'tag','w_da','w_score','gate_deg','flip_deg','flip_penalty_deg', ...
     'history_window','jump_thresh_deg','alpha_stable','beta_stable','gamma_stable', ...
     'burst_max_jumps','burst_reduce_factor', ...
     'kf_mae','pf_mae','ad_mae', ...
     'kf_jump','pf_jump','ad_jump', ...
     'kf_flip','pf_flip','ad_flip', ...
     'kf_rec','pf_rec','ad_rec', ...
     'obj_kf','obj_pf','obj_ad','obj_all'});
T = sortrows(T, 'obj_all', 'ascend');

out_dir = fullfile(root_dir, 'results', 'metrics', 'thar_tuning');
if exist(out_dir, 'dir') ~= 7, mkdir(out_dir); end
csv_file = fullfile(out_dir, sprintf('thar_tuning_summary_%s.csv', raw_tag));
writetable(T, csv_file);
disp(T(1:min(10,height(T)), :));
fprintf('Saved tuning summary: %s\n', csv_file);

% Re-run best config with a fixed memorable tag.
final_prefix = 'e03cand_thar_bestopt';
fprintf('\nBest tag in search: %s (obj=%.5f)\n', best_prefix, best_obj);
fprintf('Re-running best config as fixed tag: %s\n', final_prefix);
run_tracking_from_candidates(raw_tag, final_prefix, best_cfg);

best_cfg_file = fullfile(out_dir, sprintf('best_cfg_%s.txt', raw_tag));
fid = fopen(best_cfg_file, 'w');
fprintf(fid, 'best_obj=%.8f\n', best_obj);
fprintf(fid, 'best_search_tag=%s\n', char(best_prefix));
fns = fieldnames(best_cfg);
for k = 1:numel(fns)
    v = best_cfg.(fns{k});
    if isnumeric(v) && isscalar(v)
        fprintf(fid, '%s=%.10g\n', fns{k}, v);
    end
end
fclose(fid);
fprintf('Saved best cfg: %s\n', best_cfg_file);
end

function cfg = sample_cfg_local()
% Keep proven base values close, randomize THAR terms around robust ranges.
cfg = struct();
cfg.w_da = 1.0;
cfg.w_score = sample_from_list_local([0.45, 0.60, 0.75]);
cfg.gate_deg = sample_from_list_local([70, 85, 100]);
cfg.flip_deg = sample_from_list_local([105, 120, 135]);
cfg.flip_penalty = deg2rad(sample_from_list_local([15, 20, 30]));
cfg.history_window = sample_from_list_local([6, 8, 10, 12]);
cfg.jump_thresh_deg = sample_from_list_local([15, 20, 25]);
cfg.alpha_stable = sample_from_list_local([0.3, 0.5, 0.8, 1.0]);
cfg.beta_stable = sample_from_list_local([0.2, 0.5, 0.8, 1.0]);
cfg.gamma_stable = sample_from_list_local([0.15, 0.30, 0.45]);
cfg.burst_max_jumps = sample_from_list_local([0, 1, 2]);
cfg.burst_reduce_factor = sample_from_list_local([0.25, 0.35, 0.50, 0.70]);
end

function v = sample_from_list_local(a)
v = a(randi(numel(a)));
end

function [obj_all, obj_kf, obj_pf, obj_ad] = objective_local(m, b, w)
obj_kf = one_method_obj_local(m.kf, b.kf, w);
obj_pf = one_method_obj_local(m.pf, b.pf, w);
obj_ad = one_method_obj_local(m.ad, b.ad, w);
obj_all = w.obj_kf * obj_kf + w.obj_pf * obj_pf + w.obj_ad * obj_ad;
end

function obj = one_method_obj_local(m, b, w)
obj = w.mae  * safe_ratio_local(m.mae, b.mae) + ...
      w.jump * safe_ratio_local(m.jump_rate, b.jump_rate) + ...
      w.flip * safe_ratio_local(m.flip_rate, b.flip_rate) + ...
      w.rec  * safe_ratio_local(m.rec_delay, b.rec_delay);
end

function r = safe_ratio_local(x, y)
den = max(1e-8, y);
r = x / den;
end

function M = evaluate_prefix_local(root_dir, prefix, cfg)
M = struct();
M.kf = eval_one_method_local(root_dir, ['kf_' prefix '_cand'], cfg);
M.pf = eval_one_method_local(root_dir, ['pf_' prefix '_cand'], cfg);
M.ad = eval_one_method_local(root_dir, ['adaptive_' prefix '_cand'], cfg);
end

function m = eval_one_method_local(root_dir, method_tag, cfg)
data_cfg = locata_main();
index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);
if isempty(T), error('No LOCATA dicit sequences found in index.'); end

pred_dir = fullfile(root_dir, 'results', 'predictions', method_tag);
if exist(pred_dir, 'dir') ~= 7
    error('Prediction directory missing: %s', pred_dir);
end

all_err = [];
all_jump = [];
all_flip = [];
all_rec = [];

for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    seq_id = char(T.sequence_id(i));
    f = fullfile(pred_dir, [seq_id '_' method_tag '.mat']);
    if exist(f, 'file') ~= 2
        warning('Missing prediction file: %s', f);
        continue;
    end
    S = load(f, 'result');
    pred = S.result.pred.azimuth(:);
    gt = seq.gt.azimuth(:);
    n = min(numel(pred), numel(gt));
    pred = pred(1:n);
    gt = gt(1:n);
    valid = isfinite(pred) & isfinite(gt);
    pred = pred(valid);
    gt = gt(valid);
    if numel(pred) < 3
        continue;
    end
    err_deg = abs(rad2deg(wrap_to_pi_local(pred - gt)));
    all_err = [all_err; err_deg(:)]; %#ok<AGROW>

    dp = abs(rad2deg(wrap_to_pi_local(diff(pred))));
    dg = abs(rad2deg(wrap_to_pi_local(diff(gt))));
    jump_evt = dp > cfg.jump_deg;
    flip_evt = (dp > cfg.flip_deg) & (dg < cfg.gt_quiet_deg);
    all_jump = [all_jump; double(jump_evt(:))]; %#ok<AGROW>
    all_flip = [all_flip; double(flip_evt(:))]; %#ok<AGROW>

    bad_idx = find(flip_evt);
    if isempty(bad_idx)
        all_rec = [all_rec; 0]; %#ok<AGROW>
    else
        rec = zeros(numel(bad_idx),1);
        for k = 1:numel(bad_idx)
            s = bad_idx(k) + 1;
            rec(k) = cfg.recovery_horizon + 1;
            for d = 0:cfg.recovery_horizon
                j = s + d;
                if j > numel(err_deg), break; end
                if err_deg(j) <= cfg.recovery_good_err_deg
                    rec(k) = d;
                    break;
                end
            end
        end
        all_rec = [all_rec; rec(:)]; %#ok<AGROW>
    end
end

m = struct();
m.mae = mean(all_err, 'omitnan');
m.jump_rate = mean(all_jump, 'omitnan');
m.flip_rate = mean(all_flip, 'omitnan');
m.rec_delay = mean(all_rec, 'omitnan');
if ~isfinite(m.rec_delay), m.rec_delay = 0; end
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2*pi) - pi;
end
