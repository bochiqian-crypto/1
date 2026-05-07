function [best_az, best_el, best_score, best_idx, state, dbg] = viterbi_doa_tracker(cand_az, cand_el, cand_score, state, cfg)
% viterbi_doa_tracker
% Sliding-window Viterbi tracker on Top-K DOA candidates.
%
% Node cost:
%   C_obs(w,k) = -w_obs * score_norm(w,k)
% Transition cost:
%   C_trans(i,j) = w_trans * angdiff_deg(theta_{w-1,i}, theta_{w,j}) / 180

best_az = NaN;
best_el = NaN;
best_score = NaN;
best_idx = NaN;
dbg = struct();

if nargin < 4 || isempty(state)
    state = struct();
end
if isempty(cand_az)
    return;
end

W = get_cfg_local(cfg, 'viterbi_window', 10);
K = min(get_cfg_local(cfg, 'viterbi_topK', 15), numel(cand_az));

if ~isfield(state, 'buf_az') || isempty(state.buf_az) || size(state.buf_az, 1) ~= W || size(state.buf_az, 2) ~= K
    state.buf_az = nan(W, K);
    state.buf_el = nan(W, K);
    state.buf_score = nan(W, K);
    state.valid_k = zeros(W, 1);
    state.n_filled = 0;
    state.prev_out_az = NaN;
end

az_row = nan(1, K);
el_row = nan(1, K);
sc_row = nan(1, K);
az_row(1:K) = cand_az(1:K);
el_row(1:K) = cand_el(1:K);
sc_row(1:K) = cand_score(1:K);

state.buf_az = [state.buf_az(2:end, :); az_row];
state.buf_el = [state.buf_el(2:end, :); el_row];
state.buf_score = [state.buf_score(2:end, :); sc_row];
state.valid_k = [state.valid_k(2:end); K];
state.n_filled = min(W, state.n_filled + 1);

nW = state.n_filled;
S = state.buf_score(end - nW + 1:end, :);
A = state.buf_az(end - nW + 1:end, :);
E = state.buf_el(end - nW + 1:end, :);
V = state.valid_k(end - nW + 1:end);

obs = inf(nW, K);
w_obs = get_cfg_local(cfg, 'viterbi_w_obs', 1.0);
for w = 1:nW
    kw = V(w);
    if kw < 1
        continue;
    end
    sw = S(w, 1:kw);
    % Keep cross-frame absolute score scale; avoid per-frame re-normalization.
    obs(w, 1:kw) = -w_obs * sw;
end

acc = inf(nW, K);
tb = nan(nW, K);
acc(1, 1:V(1)) = obs(1, 1:V(1));
if get_cfg_local(cfg, 'viterbi_use_prev_anchor', true) && isfinite(state.prev_out_az)
    w_anchor = get_cfg_local(cfg, 'viterbi_prev_anchor_w', 0.05);
    for j = 1:V(1)
        d0 = abs(rad2deg(wrap_to_pi_local(A(1, j) - state.prev_out_az)));
        acc(1, j) = acc(1, j) + w_anchor * (d0 / 180);
    end
end

w_trans = get_cfg_local(cfg, 'viterbi_w_trans', 0.20);
for w = 2:nW
    kp = V(w - 1);
    kc = V(w);
    for j = 1:kc
        if ~isfinite(obs(w, j))
            continue;
        end
        cmin = inf;
        imin = NaN;
        for i = 1:kp
            if ~isfinite(acc(w - 1, i))
                continue;
            end
            da = abs(rad2deg(wrap_to_pi_local(A(w, j) - A(w - 1, i))));
            c = acc(w - 1, i) + w_trans * (da / 180) + obs(w, j);
            if c < cmin
                cmin = c;
                imin = i;
            end
        end
        acc(w, j) = cmin;
        tb(w, j) = imin;
    end
end

[~, end_idx] = min(acc(nW, 1:V(nW)));
path = nan(nW, 1);
path(nW) = end_idx;
for w = nW:-1:2
    path(w - 1) = tb(w, path(w));
    if ~isfinite(path(w - 1))
        path(w - 1) = path(w);
    end
end

delay = get_cfg_local(cfg, 'viterbi_delay_frames', 0);
out_w = max(1, nW - delay);
out_k = path(out_w);
if ~isfinite(out_k)
    [~, out_k] = min(acc(nW, 1:V(nW)));
    out_w = nW;
end

best_az = A(out_w, out_k);
best_el = E(out_w, out_k);
best_score = S(out_w, out_k);
if out_w == nW
    best_idx = out_k;
else
    best_idx = NaN;
end

state.prev_out_az = best_az;
dbg.acc = acc;
dbg.path = path;
dbg.out_w = out_w;
dbg.out_k = out_k;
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
