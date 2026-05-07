function [best_az, best_el, best_score, best_idx, state, dbg] = mht_select_doa_candidate(cand_az, cand_el, cand_score, state, cfg)
% mht_select_doa_candidate
% Lightweight MHT with fixed K tracks and cumulative cost.

best_az = NaN;
best_el = NaN;
best_score = NaN;
best_idx = NaN;
dbg = struct();

if isempty(cand_az)
    return;
end

Kcand = min(numel(cand_az), get_cfg_local(cfg, 'tdr_topK', numel(cand_az)));
cand_az = cand_az(1:Kcand);
cand_el = cand_el(1:Kcand);
cand_score = cand_score(1:Kcand);

if ~isfield(state, 'tracks') || isempty(state.tracks)
    state = init_tracks_local(cand_az, cand_el, cand_score, cfg);
end

score_shift = cand_score - min(cand_score);
if max(score_shift) > 0
    S = score_shift / max(score_shift);
else
    S = zeros(size(score_shift));
end

w_obs = get_cfg_local(cfg, 'mht_w_obs', 1.0);
w_smooth = get_cfg_local(cfg, 'mht_w_smooth', 0.15);
w_flip = get_cfg_local(cfg, 'mht_w_flip', 0.5);
flip_win = get_cfg_local(cfg, 'mht_flip_window_deg', [160, 200]);

for t = 1:numel(state.tracks)
    tr = state.tracks(t);
    if ~tr.alive
        continue;
    end
    if ~isfinite(tr.last_az)
        [~, idx] = max(S);
        tr.last_az = cand_az(idx);
        tr.last_el = cand_el(idx);
        tr.cost = tr.cost - w_obs * S(idx);
        tr.age = tr.age + 1;
        tr.path_idx(end+1,1) = idx; %#ok<AGROW>
        state.tracks(t) = tr;
        continue;
    end

    delta_deg = abs(rad2deg(wrap_to_pi_local(cand_az - tr.last_az)));
    delta_norm = delta_deg / 180;
    flip_hit = delta_deg >= flip_win(1) & delta_deg <= flip_win(2);
    step_cost = -w_obs * S + w_smooth * delta_norm + w_flip * double(flip_hit);
    [cmin, idx] = min(step_cost);

    tr.last_az = cand_az(idx);
    tr.last_el = cand_el(idx);
    tr.cost = tr.cost + cmin;
    tr.age = tr.age + 1;
    tr.path_idx(end+1,1) = idx; %#ok<AGROW>
    state.tracks(t) = tr;
end

state.frame_count = state.frame_count + 1;
if mod(state.frame_count, get_cfg_local(cfg, 'mht_track_prune_interval', 12)) == 0
    state = prune_tracks_local(state);
end

alive = find([state.tracks.alive]);
if isempty(alive)
    state = init_tracks_local(cand_az, cand_el, cand_score, cfg);
    alive = find([state.tracks.alive]);
end

[~, rel] = min([state.tracks(alive).cost]);
tid = alive(rel);
tr = state.tracks(tid);
best_idx = tr.path_idx(end);
best_az = cand_az(best_idx);
best_el = cand_el(best_idx);
best_score = cand_score(best_idx);

dbg.track_costs = [state.tracks.cost].';
dbg.track_alive = [state.tracks.alive].';
dbg.winner_track = tid;
end

function state = init_tracks_local(cand_az, cand_el, cand_score, cfg)
[~, ord] = sort(cand_score(:), 'descend');
nT = min(get_cfg_local(cfg, 'mht_n_tracks', 3), numel(ord));
tracks = repmat(struct('alive', true, 'last_az', NaN, 'last_el', NaN, 'cost', 0, 'age', 0, 'path_idx', []), nT, 1);
for t = 1:nT
    idx = ord(t);
    tracks(t).last_az = cand_az(idx);
    tracks(t).last_el = cand_el(idx);
    tracks(t).cost = -cand_score(idx);
    tracks(t).age = 1;
    tracks(t).path_idx = idx;
end
state = struct('tracks', tracks, 'frame_count', 1);
end

function state = prune_tracks_local(state)
alive = find([state.tracks.alive]);
if numel(alive) <= 1
    return;
end
costs = [state.tracks(alive).cost];
[~, ord] = sort(costs, 'ascend');
keep_n = max(1, ceil(numel(alive) * 0.67));
keep = alive(ord(1:keep_n));
for i = 1:numel(state.tracks)
    state.tracks(i).alive = ismember(i, keep);
end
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
