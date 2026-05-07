function [best_az, best_el, best_score, best_idx, dbg] = rerank_doa_candidates_onset(cand_az, cand_el, cand_score, prev_az, onset_db, cfg)
% rerank_doa_candidates_onset
% Haas/Onset weighting:
% - On onset: trust observation more.
% - On steady/decay: increase temporal inertia.

best_az = NaN;
best_el = NaN;
best_score = NaN;
best_idx = NaN;
dbg = struct();

if isempty(cand_az)
    return;
end

K = min(numel(cand_az), get_cfg_local(cfg, 'tdr_topK', numel(cand_az)));
cand_az = cand_az(1:K);
cand_el = cand_el(1:K);
cand_score = cand_score(1:K);

[smax, idx_max] = max(cand_score);
if ~isfinite(prev_az)
    best_idx = idx_max;
    best_az = cand_az(best_idx);
    best_el = cand_el(best_idx);
    best_score = smax;
    dbg.cost = NaN(size(cand_score));
    return;
end

score_shift = cand_score - min(cand_score);
if max(score_shift) > 0
    S = score_shift / max(score_shift);
else
    S = zeros(size(score_shift));
end

delta_deg = abs(rad2deg(wrap_to_pi_local(cand_az - prev_az)));
delta_norm = delta_deg / 180;
win = get_cfg_local(cfg, 'tdr_flip_window_deg', [160, 200]);
flip_hit = delta_deg >= win(1) & delta_deg <= win(2);

rise_db = get_cfg_local(cfg, 'onset_rise_db', 2.0);
boost_obs = get_cfg_local(cfg, 'onset_w_obs_boost', 0.6);
boost_smooth = get_cfg_local(cfg, 'onset_w_smooth_boost', 0.25);
alpha = min(max(onset_db / max(rise_db, 1e-6), -1), 1);

w_obs = get_cfg_local(cfg, 'tdr_w_obs', 1.0) + max(alpha, 0) * boost_obs;
w_smooth = get_cfg_local(cfg, 'tdr_w_smooth', 0.15) + max(-alpha, 0) * boost_smooth;
w_flip = get_cfg_local(cfg, 'tdr_w_flip', 0.5) + max(-alpha, 0) * 0.2;

cost = -w_obs * S + w_smooth * delta_norm + w_flip * double(flip_hit);
[~, best_idx] = min(cost);
best_az = cand_az(best_idx);
best_el = cand_el(best_idx);
best_score = cand_score(best_idx);

dbg.cost = cost;
dbg.score_norm = S;
dbg.delta_deg = delta_deg;
dbg.onset_db = onset_db;
dbg.alpha = alpha;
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
