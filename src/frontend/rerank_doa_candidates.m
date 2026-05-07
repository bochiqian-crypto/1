function [best_az, best_el, best_score, best_idx, dbg, state] = rerank_doa_candidates(cand_az, cand_el, cand_score, prev_az, cfg, state)
% rerank_doa_candidates
% Temporal Disambiguation and Re-ranking (TDR):
% C_i = -w_obs * S_i + w_smooth * DeltaTheta_i + w_flip * P_i
%
% Optional reset logic (when cfg.tdr_use_track_reset = true):
% 1) Energy decay reset: selected raw score too low.
% 2) Fatigue reset: repeatedly selecting low-ranked candidate.

best_az = NaN;
best_el = NaN;
best_score = NaN;
best_idx = NaN;
dbg = struct();
if nargin < 6 || isempty(state)
    state = struct();
end
if ~isfield(state, 'prev_az')
    state.prev_az = prev_az;
end
if ~isfield(state, 'fatigue_count')
    state.fatigue_count = 0;
end
if ~isfield(state, 'reset_count')
    state.reset_count = 0;
end

if isempty(cand_az)
    return;
end

K = min(numel(cand_az), get_cfg_local(cfg, 'tdr_topK', numel(cand_az)));
cand_az = cand_az(1:K);
cand_el = cand_el(1:K);
cand_score = cand_score(1:K);

[smax, idx_max] = max(cand_score);
if ~isfinite(state.prev_az)
    best_idx = idx_max;
    best_az = cand_az(best_idx);
    best_el = cand_el(best_idx);
    best_score = smax;
    state.prev_az = best_az;
    state.fatigue_count = 0;
    dbg.cost = NaN(size(cand_score));
    dbg.reset_triggered = false;
    return;
end

score_shift = cand_score - min(cand_score);
if max(score_shift) > 0
    S = score_shift / max(score_shift);
else
    S = zeros(size(score_shift));
end

delta_deg = abs(rad2deg(wrap_to_pi_local(cand_az - state.prev_az)));
delta_norm = delta_deg / 180;
win = get_cfg_local(cfg, 'tdr_flip_window_deg', [160, 200]);
flip_hit = delta_deg >= win(1) & delta_deg <= win(2);

w_obs = get_cfg_local(cfg, 'tdr_w_obs', 1.0);
w_smooth = get_cfg_local(cfg, 'tdr_w_smooth', 0.15);
w_flip = get_cfg_local(cfg, 'tdr_w_flip', 0.5);

cost = -w_obs * S + w_smooth * delta_norm + w_flip * double(flip_hit);
[~, best_idx] = min(cost);
best_az = cand_az(best_idx);
best_el = cand_el(best_idx);
best_score = cand_score(best_idx);

% Reset logic to escape "smooth but wrong" tracks.
use_reset = get_cfg_local(cfg, 'tdr_use_track_reset', false);
need_reset = false;
reason_energy = false;
reason_fatigue = false;
if use_reset
    e_thr = get_cfg_local(cfg, 'tdr_reset_energy_threshold', 0.20);
    if best_score < e_thr
        need_reset = true;
        reason_energy = true;
    end

    top_rank_limit = get_cfg_local(cfg, 'tdr_reset_rank_limit', 3);
    max_fatigue = get_cfg_local(cfg, 'tdr_reset_max_fatigue_frames', 4);
    if best_idx > top_rank_limit
        state.fatigue_count = state.fatigue_count + 1;
    else
        state.fatigue_count = 0;
    end
    if state.fatigue_count >= max_fatigue
        need_reset = true;
        reason_fatigue = true;
    end

    if need_reset
        [~, idx_force] = max(cand_score);
        if get_cfg_local(cfg, 'tdr_reset_force_rank1', true)
            best_idx = idx_force;
            best_az = cand_az(best_idx);
            best_el = cand_el(best_idx);
            best_score = cand_score(best_idx);
        end
        state.prev_az = NaN;
        state.fatigue_count = 0;
        state.reset_count = state.reset_count + 1;
    else
        state.prev_az = best_az;
    end
else
    state.prev_az = best_az;
    state.fatigue_count = 0;
end

dbg.cost = cost;
dbg.delta_deg = delta_deg;
dbg.delta_norm = delta_norm;
dbg.score_norm = S;
dbg.flip_hit = flip_hit;
dbg.reset_triggered = need_reset;
dbg.reset_reason_energy = reason_energy;
dbg.reset_reason_fatigue = reason_fatigue;
dbg.fatigue_count = state.fatigue_count;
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
