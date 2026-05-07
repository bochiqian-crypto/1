function run_tracking_from_candidates(raw_tag, out_prefix, tune_cfg)
% run_tracking_from_candidates
% Tracker-side decision from candidate pools (NN only denoises spectrum).
%
% Inputs:
%   raw_tag    prediction tag containing pred.cand_az / pred.cand_score
%   out_prefix output tag prefix
%   tune_cfg   optional struct for candidate ranking:
%              .w_da, .w_score, .gate_deg, .flip_deg, .flip_penalty
%              .history_window, .jump_thresh_deg
%              .alpha_stable, .beta_stable, .gamma_stable
%              .burst_max_jumps, .burst_reduce_factor
%              .R_base_deg, .q_scale, .adaptive_R_scale
%              .use_history_adaptive
%              .use_phys_score, .w_phys
%
% Outputs:
%   results/predictions/kf_<out_prefix>_cand
%   results/predictions/pf_<out_prefix>_cand
%   results/predictions/adaptive_<out_prefix>_cand

if nargin < 1 || isempty(raw_tag), raw_tag = 'nn_srp_e03'; end
if nargin < 2 || isempty(out_prefix), out_prefix = char(raw_tag); end
if nargin < 3 || isempty(tune_cfg), tune_cfg = struct(); end

tune = default_tune_cfg_local();
fn = fieldnames(tune_cfg);
for i = 1:numel(fn)
    tune.(fn{i}) = tune_cfg.(fn{i});
end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));
addpath(fullfile(root_dir, 'configs', 'tracker'));
addpath(fullfile(root_dir, 'configs', 'eval'));

data_cfg = locata_main();
kf_cfg = kf_default();
pf_cfg = pf_default();
trk_cfg = main_adaptive_v1();
eval_cfg = default_eval();

index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);
if isempty(T), error('No LOCATA dicit sequences found in index.'); end

raw_pred_dir = fullfile(root_dir, 'results', 'predictions', raw_tag);
tags = struct( ...
    'kf', ['kf_' out_prefix '_cand'], ...
    'pf', ['pf_' out_prefix '_cand'], ...
    'adp', ['adaptive_' out_prefix '_cand']);

ensure_dir_local(fullfile(root_dir, 'results', 'predictions', tags.kf));
ensure_dir_local(fullfile(root_dir, 'results', 'predictions', tags.pf));
ensure_dir_local(fullfile(root_dir, 'results', 'predictions', tags.adp));
ensure_dir_local(fullfile(root_dir, 'results', 'metrics', tags.kf));
ensure_dir_local(fullfile(root_dir, 'results', 'metrics', tags.pf));
ensure_dir_local(fullfile(root_dir, 'results', 'metrics', tags.adp));

rows_kf = cell(height(T), 5);
rows_pf = cell(height(T), 5);
rows_ad = cell(height(T), 5);

for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    seq_id = char(T.sequence_id(i));
    f_raw = fullfile(raw_pred_dir, [seq_id '_' raw_tag '.mat']);
    if exist(f_raw, 'file') ~= 2
        error('Missing prediction file: %s', f_raw);
    end
    S = load(f_raw, 'result');

    pred = S.result.pred;
    cand_az = get_field_local(pred, 'cand_az', []);
    cand_score = get_field_local(pred, 'cand_score', []);
    cand_phys = get_field_local(pred, 'cand_phys', []);
    if isempty(cand_az) || isempty(cand_score)
        warning('No candidate fields found in %s, fallback to single azimuth.', f_raw);
        az = pred.azimuth(:);
        cand_az = az;
        cand_score = ones(size(az));
        cand_phys = zeros(size(az));
    end
    if isvector(cand_az), cand_az = cand_az(:); end
    if isvector(cand_score), cand_score = cand_score(:); end
    if isempty(cand_phys)
        cand_phys = zeros(size(cand_score));
    end
    if isvector(cand_phys), cand_phys = cand_phys(:); end
    N = min([size(cand_az,1), size(cand_score,1), size(cand_phys,1), numel(seq.timestamps)]);
    cand_az = cand_az(1:N, :);
    cand_score = cand_score(1:N, :);
    cand_phys = cand_phys(1:N, :);
    t = seq.timestamps(1:N);
    gt = seq.gt.azimuth(1:N);

    dt = median(diff(t), 'omitnan');
    if ~isfinite(dt) || dt <= 0, dt = 0.01; end

    % --- KF with candidate selection ---
    kf_state = init_state_from_candidates_local(cand_az, cand_score);
    kf_cfg_use = kf_cfg;
    kf_cfg_use.R_base = (deg2rad(tune.R_base_deg))^2;
    if isfield(kf_cfg_use, 'Q_base')
        kf_cfg_use.Q_base = kf_cfg_use.Q_base * tune.q_scale;
    end
    az_kf = nan(N,1); el_kf = zeros(N,1);
    inn_kf = nan(N,1); pick_kf = nan(N,1); lost_kf = false(N,1);
    hist_kf = init_history_local(tune, kf_state.x(1));
    for k = 1:N
        st_pred = predict_state_cv(kf_state, dt, kf_cfg_use);
        [z_fused, pick, r_eff, is_lost] = probabilistic_observation_local(cand_az(k,:), cand_score(k,:), cand_phys(k,:), st_pred.x(1), tune); %#ok<ASGLU>
        if is_lost || ~isfinite(z_fused)
            % Lost mode: do not force a potentially wrong update.
            kf_state = st_pred;
            if isfield(kf_state, 'P')
                kf_state.P = kf_state.P + tune.Q_lost_scale * eye(size(kf_state.P));
            end
            lost_kf(k) = true;
        else
            kf_cfg_step = kf_cfg_use;
            kf_cfg_step.R_base = (deg2rad(r_eff))^2;
            kf_state = kalman_update_fixedR(st_pred, z_fused, kf_cfg_step);
        end
        az_kf(k) = kf_state.x(1);
        inn_kf(k) = get_field_local(kf_state, 'innovation', NaN);
        pick_kf(k) = pick;
        hist_kf = update_history_local(hist_kf, az_kf(k), tune);
    end
    save_result_local(root_dir, tags.kf, seq_id, struct('azimuth', az_kf, 'elevation', el_kf, 'innovation', inn_kf, 'chosen_cand_idx', pick_kf, 'lost_flag', lost_kf), t, raw_tag, tune);
    m_kf = eval_local(seq, az_kf, gt, [tags.kf '_from_' raw_tag], eval_cfg);
    rows_kf(i,:) = {string(seq_id), string(m_kf.method_name), m_kf.mae, m_kf.rmse, m_kf.n_valid};

    % --- PF with candidate pool ---
    pf_cfg_use = pf_cfg;
    pf_cfg_use.dt = dt;
    if isfield(pf_cfg_use, 'pf_proc_az_std')
        pf_cfg_use.pf_proc_az_std = pf_cfg_use.pf_proc_az_std * sqrt(max(tune.q_scale, 1e-6));
    end
    if isfield(pf_cfg_use, 'pf_proc_v_std')
        pf_cfg_use.pf_proc_v_std = pf_cfg_use.pf_proc_v_std * sqrt(max(tune.q_scale, 1e-6));
    end
    pf_state = init_pf_from_candidates_local(cand_az, cand_score, pf_cfg_use);
    az_pf = nan(N,1); el_pf = zeros(N,1); neff = nan(N,1);
    for k = 1:N
        obs = struct();
        [ca, cs, cp] = valid_candidates_local(cand_az(k,:), cand_score(k,:), cand_phys(k,:));
        cs = fuse_score_local(cs, cp, tune);
        [ca, cs] = gate_candidates_local(ca, cs, pf_state.x(1), tune);
        obs.cand_az = ca;
        obs.cand_score = cs;
        pf_state = particle_filter_update(pf_state, obs, pf_cfg_use);
        az_pf(k) = pf_state.x(1);
        neff(k) = pf_state.neff;
    end
    save_result_local(root_dir, tags.pf, seq_id, struct('azimuth', az_pf, 'elevation', el_pf, 'neff', neff), t, raw_tag, tune);
    m_pf = eval_local(seq, az_pf, gt, [tags.pf '_from_' raw_tag], eval_cfg);
    rows_pf(i,:) = {string(seq_id), string(m_pf.method_name), m_pf.mae, m_pf.rmse, m_pf.n_valid};

    % --- Adaptive KF with candidate selection ---
    trk_cfg_use = trk_cfg;
    if isfield(trk_cfg_use, 'Q_base')
        trk_cfg_use.Q_base = trk_cfg_use.Q_base * tune.q_scale;
    end
    if isfield(trk_cfg_use, 'R_min')
        trk_cfg_use.R_min = trk_cfg_use.R_min * tune.adaptive_R_scale;
    end
    if isfield(trk_cfg_use, 'R_max')
        trk_cfg_use.R_max = trk_cfg_use.R_max * tune.adaptive_R_scale;
    end
    ad_state = init_state_from_candidates_local(cand_az, cand_score);
    az_ad = nan(N,1); el_ad = zeros(N,1);
    inn_ad = nan(N,1); q_ad = nan(N,1); rt_ad = nan(N,1); acc_ad = false(N,1);
    hist = struct('innovation', NaN);
    hist_ad = init_history_local(tune, ad_state.x(1));
    for k = 1:N
        st_pred = predict_state_cv(ad_state, dt, trk_cfg_use);
        [z, pick, r_eff, is_lost] = probabilistic_observation_local(cand_az(k,:), cand_score(k,:), cand_phys(k,:), st_pred.x(1), tune); %#ok<ASGLU>
        if is_lost || ~isfinite(z)
            ad_state = st_pred;
            if isfield(ad_state, 'P')
                ad_state.P = ad_state.P + tune.Q_lost_scale * eye(size(ad_state.P));
            end
            az_ad(k) = ad_state.x(1);
            inn_ad(k) = NaN;
            q_ad(k) = 0;
            rt_ad(k) = NaN;
            acc_ad(k) = false;
            hist_ad = update_history_local(hist_ad, az_ad(k), tune);
            continue;
        end
        [~, cs_all, cp_all] = valid_candidates_local(cand_az(k,:), cand_score(k,:), cand_phys(k,:));
        cs_all = fuse_score_local(cs_all, cp_all, tune);
        feat = struct('score', max(cs_all, [], 'omitnan'), 'conf_peak', max(cs_all, [], 'omitnan'));
        obs = struct('azimuth', z);
        q = compute_observation_quality_rule(obs, feat, hist, trk_cfg_use);
        % Couple robust update with candidate uncertainty.
        q.r = (deg2rad(r_eff))^2;
        upd = robust_kalman_update(st_pred, obs, q, trk_cfg_use);
        ad_state = upd;
        az_ad(k) = ad_state.x(1);
        inn_ad(k) = upd.innovation;
        q_ad(k) = q.q;
        rt_ad(k) = upd.R_t;
        acc_ad(k) = upd.accept_flag;
        hist.innovation = upd.innovation;
        hist_ad = update_history_local(hist_ad, az_ad(k), tune);
    end
    save_result_local(root_dir, tags.adp, seq_id, struct('azimuth', az_ad, 'elevation', el_ad, 'innovation', inn_ad, 'quality_q', q_ad, 'R_t', rt_ad, 'accept_flag', acc_ad), t, raw_tag, tune);
    m_ad = eval_local(seq, az_ad, gt, [tags.adp '_from_' raw_tag], eval_cfg);
    rows_ad(i,:) = {string(seq_id), string(m_ad.method_name), m_ad.mae, m_ad.rmse, m_ad.n_valid};
end

write_metrics_local(root_dir, tags.kf, rows_kf);
write_metrics_local(root_dir, tags.pf, rows_pf);
write_metrics_local(root_dir, tags.adp, rows_ad);
fprintf('Done: candidate-driven tracking from %s\n', raw_tag);
end

function tune = default_tune_cfg_local()
tune = struct();
tune.w_da = 1.0;
tune.w_score = 0.60;
tune.gate_deg = 35;          % tightened physical gate
tune.flip_deg = 90;          % strict large-jump threshold
tune.flip_penalty = deg2rad(45);
tune.R_base_deg = 20;        % increase observation uncertainty for KF
tune.q_scale = 0.10;         % reduce process noise (higher inertia)
tune.adaptive_R_scale = 1.40;
tune.use_phys_score = true;
tune.w_phys = 0.35;
tune.history_window = 8;     % use recent X-frame jump history
tune.jump_thresh_deg = 20;   % jump event threshold in history
tune.alpha_stable = 0.8;     % stable -> boost continuity weight
tune.beta_stable = 0.8;      % stable -> boost flip penalty
tune.gamma_stable = 0.45;    % stable -> reduce score-only effect
tune.burst_max_jumps = 1;    % if rare jumps in history, treat as isolated spikes
tune.burst_reduce_factor = 0.35; % extra downweight for large-jump candidates
tune.use_history_adaptive = false; % safety default: disable THAR behavior
tune.lost_conf_thresh = 0.22;   % low candidate confidence => skip update
tune.lost_gate_deg = 60;        % all candidates too far => skip update
tune.reacq_global = true;       % allow global scan via probabilistic fusion
tune.R_min_deg = 14;            % adaptive measurement noise floor
tune.R_max_deg = 30;            % adaptive measurement noise ceiling
tune.R_var_gain = 1.2;          % spread-to-R sensitivity
tune.Q_lost_scale = (deg2rad(2.0))^2; % covariance inflation during lost frames
end

function ensure_dir_local(d)
if exist(d, 'dir') ~= 7, mkdir(d); end
end

function v = get_field_local(s, name, default_v)
if isfield(s, name), v = s.(name); else, v = default_v; end
end

function state = init_state_from_candidates_local(cand_az, cand_score)
[ca, cs] = valid_candidates_local(cand_az(1,:), cand_score(1,:));
if isempty(ca)
    z0 = 0;
else
    [~, id] = max(cs);
    z0 = ca(id);
end
state = struct();
state.x = [z0; 0];
state.P = diag([deg2rad(45)^2, deg2rad(120)^2]);
end

function state = init_pf_from_candidates_local(cand_az, cand_score, cfg)
[ca, cs] = valid_candidates_local(cand_az(1,:), cand_score(1,:));
if isempty(ca)
    z0 = 0;
else
    [~, id] = max(cs);
    z0 = ca(id);
end
Np = cfg.pf_num_particles;
state = struct();
state.particles_az = wrap_to_pi_local(z0 + deg2rad(12) * randn(Np,1));
state.particles_v = deg2rad(4) * randn(Np,1);
state.w = ones(Np,1) / Np;
state.x = [z0; 0];
state.neff = Np;
end

function [ca, cs, cp] = valid_candidates_local(ca_row, cs_row, cp_row)
ca = ca_row(:);
cs = cs_row(:);
if nargin < 3 || isempty(cp_row)
    cp = zeros(size(cs));
else
    cp = cp_row(:);
end
m = isfinite(ca) & isfinite(cs) & isfinite(cp);
ca = ca(m); cs = cs(m); cp = cp(m);
if isempty(ca), return; end
cs = cs - min(cs);
if max(cs) > 0
    cs = cs ./ max(cs);
else
    cs = ones(size(cs));
end
cp = cp - min(cp);
if max(cp) > 0
    cp = cp ./ max(cp);
else
    cp = zeros(size(cp));
end
end

function [ca_g, cs_g] = gate_candidates_local(ca, cs, az_pred, tune)
ca_g = ca;
cs_g = cs;
if isempty(ca), return; end
if isfinite(az_pred) && isfinite(tune.gate_deg) && tune.gate_deg > 0
    d = abs(wrap_to_pi_local(ca - az_pred));
    m = d <= deg2rad(tune.gate_deg);
    if any(m)
        ca_g = ca(m);
        cs_g = cs(m);
        if max(cs_g) > 0, cs_g = cs_g ./ max(cs_g); end
    end
end
end

function [z_fused, pick, r_eff_deg, is_lost] = probabilistic_observation_local(ca_row, cs_row, cp_row, az_pred, tune)
[ca, cs, cp] = valid_candidates_local(ca_row, cs_row, cp_row);
if isempty(ca)
    z_fused = NaN; pick = NaN; r_eff_deg = tune.R_max_deg; is_lost = true; return;
end
cs = fuse_score_local(cs, cp, tune);
[ca, cs] = gate_candidates_local(ca, cs, az_pred, tune);
if isempty(ca)
    z_fused = NaN; pick = NaN; r_eff_deg = tune.R_max_deg; is_lost = true; return;
end
% innovation-like distance likelihood on circular domain
d = abs(wrap_to_pi_local(ca - az_pred));
sig = deg2rad(max(8.0, tune.gate_deg * 0.45));
lik = cs(:) .* exp(-0.5 * (d(:) ./ sig).^2);
if all(~isfinite(lik)) || sum(lik) <= 0
    z_fused = NaN; pick = NaN; r_eff_deg = tune.R_max_deg; is_lost = true; return;
end
beta = lik ./ (sum(lik) + eps);
% lost condition: no sufficiently confident candidate or all too far
[mx, id] = max(beta);
pick = id;
if mx < tune.lost_conf_thresh || min(rad2deg(d)) > tune.lost_gate_deg
    is_lost = true;
else
    is_lost = false;
end
% circular mean fusion
z_fused = angle(sum(beta .* exp(1j * ca)));
% adaptive measurement variance from candidate spread
dc = abs(wrap_to_pi_local(ca - z_fused));
var_deg = sum(beta .* (rad2deg(dc).^2));
r_eff_deg = tune.R_min_deg + tune.R_var_gain * sqrt(max(0, var_deg));
r_eff_deg = min(max(r_eff_deg, tune.R_min_deg), tune.R_max_deg);
end

function csf = fuse_score_local(cs, cp, tune)
if isempty(cs)
    csf = cs;
    return;
end
if ~isfield(tune, 'use_phys_score') || ~tune.use_phys_score
    csf = cs;
    return;
end
w = min(max(tune.w_phys, 0), 1);
csf = (1 - w) * cs + w * cp;
if max(csf) > 0
    csf = csf ./ max(csf);
end
end

function s = init_history_local(tune, az0)
s = struct();
s.prev_az = az0;
s.jump_buf = false(max(1, round(tune.history_window)), 1);
s.ptr = 1;
s.n_seen = 0;
end

function s = update_history_local(s, az_now, tune)
if ~isfinite(az_now)
    return;
end
if isfinite(s.prev_az)
    d = abs(wrap_to_pi_local(az_now - s.prev_az));
    s.jump_buf(s.ptr) = d > deg2rad(tune.jump_thresh_deg);
    s.ptr = s.ptr + 1;
    if s.ptr > numel(s.jump_buf), s.ptr = 1; end
    s.n_seen = min(s.n_seen + 1, numel(s.jump_buf));
end
s.prev_az = az_now;
end

function [t_eff, is_burst_rare] = history_weight_local(s, tune)
t_eff = tune;
if ~isfield(tune, 'use_history_adaptive') || ~tune.use_history_adaptive
    is_burst_rare = false;
    return;
end
if s.n_seen <= 0
    is_burst_rare = false;
    return;
end
r = mean(double(s.jump_buf(1:s.n_seen)));           % jump ratio in recent X frames
stability = exp(-3.0 * r);                          % stable -> near 1
t_eff.w_da = tune.w_da * (1 + tune.alpha_stable * stability);
t_eff.flip_penalty = tune.flip_penalty * (1 + tune.beta_stable * stability);
t_eff.w_score = tune.w_score * (1 - tune.gamma_stable * stability);
jump_count = sum(s.jump_buf(1:s.n_seen));
is_burst_rare = jump_count <= tune.burst_max_jumps;
end

function save_result_local(root_dir, tag, seq_id, pred_struct, timestamps, src_tag, tune)
result = struct();
result.sequence_id = seq_id;
result.method_name = [tag '_from_' src_tag];
result.timestamps = timestamps(:);
result.pred = pred_struct;
result.config = struct('source_tag', src_tag, 'candidate_tune', tune);
out_file = fullfile(root_dir, 'results', 'predictions', tag, [seq_id '_' tag '.mat']);
save_sequence_result(out_file, result);
end

function m = eval_local(seq, az, gt, method_name, eval_cfg)
result = struct();
result.sequence_id = seq.meta.sequence_id;
result.method_name = method_name;
result.timestamps = seq.timestamps(1:numel(az));
result.pred = struct('azimuth', az(:), 'elevation', zeros(numel(az),1));
tmp_seq = seq;
tmp_seq.gt.azimuth = gt(:);
m = evaluate_sequence(result, tmp_seq, eval_cfg);
end

function write_metrics_local(root_dir, tag, rows)
M = cell2table(rows, 'VariableNames', {'sequence_id','method_name','mae_deg','rmse_deg','n_valid'});
mf = fullfile(root_dir, 'results', 'metrics', tag, [tag '_metrics.csv']);
writetable(M, mf);
fprintf('Saved metrics: %s\n', mf);
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2*pi) - pi;
end
