function [az_hat, el_hat, conf, cand_az, cand_el, cand_score, tracker_state] = estimate_doa_srp_locata(seg, fs, mic_pos, cfg, tracker_state)
% estimate_doa_srp_locata
% SRP-PHAT far-field DOA estimation with azimuth/elevation search.
%
% Inputs:
%   seg      - frame_len x M audio frame
%   fs       - sample rate
%   mic_pos  - M x 3 microphone positions in array frame (meters)
%   cfg      - frontend config
%
% Outputs:
%   az_hat   - azimuth estimate (radians)
%   el_hat   - elevation estimate (radians)
%   conf     - peak contrast confidence
%   tracker_state - optional state for in-function Viterbi tracker

if nargin < 5
    tracker_state = [];
end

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
fmask_base = (f >= cfg.freq_low) & (f <= cfg.freq_high);
fmask_base(1) = false;
fmask = fmask_base;
if get_cfg_local(cfg, 'use_dpd_masking', false)
    dpd_mask = compute_dpd_mask_local(X, fmask_base, cfg);
    fmask = fmask_base & dpd_mask;
end

max_d = 0;
for i = 1:M
    for j = i+1:M
        max_d = max(max_d, norm(r(:, i) - r(:, j)));
    end
end
maxlag = ceil((max_d / c) * fs) + 2;
Ng = 2 * maxlag + 1;

pairs = build_pairs_local(M, cfg.pair_mode);
pair_w = ones(size(pairs, 1), 1);
if get_cfg_local(cfg, 'use_qgcc2', false)
    [pairs, pair_w] = build_refsrc_pairs_local(M, cfg, use_mics, seg);
end
if get_cfg_local(cfg, 'use_mcc_phat', false)
    pair_w = pair_w .* mcc_pair_weights_local(X, fmask, pairs);
end
P = size(pairs, 1);
az_grid = deg2rad(cfg.az_grid_deg);
el_grid = deg2rad(cfg.el_grid_deg);
spec = zeros(numel(az_grid), numel(el_grid));
if get_cfg_local(cfg, 'use_physical_fusion', false)
    % New physical fusion frontend:
    % S_phys = w_music * S_music + w_mvdr * S_mvdr + w_srp * S_srp
    spec_srp = compute_srp_spec_local(X, fs, r, cfg, az_grid, el_grid, fmask, pairs, pair_w, maxlag, c);
    spec_music = compute_ss_music_spec_local(X, fs, r, cfg, az_grid, el_grid, fmask);
    spec_mvdr = compute_mvdr_spec_local(X, fs, r, cfg, az_grid, el_grid, fmask);
    w_music = get_cfg_local(cfg, 'fusion_w_music', 0.45);
    w_mvdr  = get_cfg_local(cfg, 'fusion_w_mvdr',  0.45);
    w_srp   = get_cfg_local(cfg, 'fusion_w_srp',   0.10);
    wsum = max(w_music + w_mvdr + w_srp, 1e-12);
    w_music = w_music / wsum;
    w_mvdr = w_mvdr / wsum;
    w_srp = w_srp / wsum;
    spec = w_music * normalize_spec_local(spec_music) + ...
           w_mvdr * normalize_spec_local(spec_mvdr) + ...
           w_srp * normalize_spec_local(spec_srp);
    flat = sort(spec(:), 'descend');
    if numel(flat) >= 2
        best = flat(1);
        second_best = flat(2);
    else
        best = flat(1);
        second_best = flat(1);
    end
    [~, imax] = max(spec(:));
    [ia_max, ie_max] = ind2sub(size(spec), imax);
    best_az = az_grid(ia_max);
    best_el = el_grid(ie_max);
elseif get_cfg_local(cfg, 'use_ss_music', false)
    spec = compute_ss_music_spec_local(X, fs, r, cfg, az_grid, el_grid, fmask);
    flat = sort(spec(:), 'descend');
    if numel(flat) >= 2
        best = flat(1);
        second_best = flat(2);
    else
        best = flat(1);
        second_best = flat(1);
    end
    [~, imax] = max(spec(:));
    [ia_max, ie_max] = ind2sub(size(spec), imax);
    best_az = az_grid(ia_max);
    best_el = el_grid(ie_max);
elseif get_cfg_local(cfg, 'use_phase_coherence', false)
    spec = compute_phase_coherence_spec_local(X, fs, r, cfg, az_grid, el_grid, fmask, pairs, pair_w, c);
    flat = sort(spec(:), 'descend');
    if numel(flat) >= 2
        best = flat(1);
        second_best = flat(2);
    else
        best = flat(1);
        second_best = flat(1);
    end
    [~, imax] = max(spec(:));
    [ia_max, ie_max] = ind2sub(size(spec), imax);
    best_az = az_grid(ia_max);
    best_el = el_grid(ie_max);
else
    spec = compute_srp_spec_local(X, fs, r, cfg, az_grid, el_grid, fmask, pairs, pair_w, maxlag, c);
    flat = sort(spec(:), 'descend');
    if numel(flat) >= 2
        best = flat(1);
        second_best = flat(2);
    else
        best = flat(1);
        second_best = flat(1);
    end
    [~, imax] = max(spec(:));
    [ia_max, ie_max] = ind2sub(size(spec), imax);
    best_az = az_grid(ia_max);
    best_el = el_grid(ie_max);
end

az_hat = best_az;
el_hat = best_el;
conf = (best - second_best) / max(abs(best), 1e-9);

% Candidate list for ambiguity handling.
if get_cfg_local(cfg, 'use_subband_coherence_fullspec', false)
    coh_spec = compute_subband_coherence_spec_local(spec, az_grid, el_grid, X, fs, r, pairs, pair_w, cfg, maxlag, c);
    [cand_az, cand_el, cand_score] = topk_candidates_local(coh_spec, az_grid, el_grid, cfg);
    if ~isempty(cand_az)
        [~, id] = max(cand_score);
        az_hat = cand_az(id);
        el_hat = cand_el(id);
    end
else
    [cand_az, cand_el, cand_score] = topk_candidates_local(spec, az_grid, el_grid, cfg);
    if get_cfg_local(cfg, 'use_subband_coherence', false) && ~isempty(cand_az)
        cand_score = apply_subband_consistency_local(cand_az, cand_el, cand_score, X, fs, r, pairs, pair_w, cfg, maxlag, c);
        [~, id] = max(cand_score);
        az_hat = cand_az(id);
        el_hat = cand_el(id);
    end
end

if get_cfg_local(cfg, 'use_viterbi_tracker', false) && ~isempty(cand_az)
    [az_hat, el_hat, best_s, ~, tracker_state] = viterbi_doa_tracker(cand_az, cand_el, cand_score, tracker_state, cfg);
    conf = best_s;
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

function [pairs, pair_w] = build_refsrc_pairs_local(M, cfg, use_mics_abs, seg)
ref_abs = get_cfg_local(cfg, 'ref_mics', []);
src_abs = get_cfg_local(cfg, 'src_mics', []);
if isempty(ref_abs)
    n_ref = max(1, round(0.2 * M));
    ref_local = (M - n_ref + 1):M;
else
    ref_local = map_abs_to_local_local(ref_abs, use_mics_abs);
end
if isempty(src_abs)
    src_local = setdiff(1:M, ref_local);
else
    src_local = map_abs_to_local_local(src_abs, use_mics_abs);
end
if isempty(src_local) || isempty(ref_local)
    pairs = build_pairs_local(M, 'allpairs');
    pair_w = ones(size(pairs, 1), 1);
    return;
end

pairs = zeros(numel(ref_local) * numel(src_local), 2);
t = 0;
pow_w = get_cfg_local(cfg, 'pair_weight_power', 0.0);
pair_w = zeros(size(pairs, 1), 1);
E = mean(seg.^2, 1);
for a = 1:numel(ref_local)
    i = ref_local(a);
    for b = 1:numel(src_local)
        j = src_local(b);
        if i == j
            continue;
        end
        t = t + 1;
        pairs(t, :) = [i, j];
        if pow_w > 0
            pair_w(t) = (E(j) + 1e-12) ^ pow_w;
        else
            pair_w(t) = 1.0;
        end
    end
end
pairs = pairs(1:t, :);
pair_w = pair_w(1:t);
if t == 0
    pairs = build_pairs_local(M, 'allpairs');
    pair_w = ones(size(pairs, 1), 1);
    return;
end
pair_w = pair_w / max(mean(pair_w), 1e-12);
end

function local_idx = map_abs_to_local_local(abs_idx, use_mics_abs)
abs_idx = abs_idx(:).';
local_idx = zeros(0,1);
for i = 1:numel(abs_idx)
    k = find(use_mics_abs == abs_idx(i), 1);
    if ~isempty(k)
        local_idx(end+1,1) = k; %#ok<AGROW>
    end
end
local_idx = unique(local_idx(:).', 'stable');
end

function G2 = secondary_gcc_spectrum_local(Xi, Xj, cfg)
if get_cfg_local(cfg, 'use_cepstral_allpass', false)
    Xi_all = allpass_component_local(Xi);
    Xj_all = allpass_component_local(Xj);
else
    Xi_all = Xi;
    Xj_all = Xj;
end
Yss = Xi_all .* conj(Xi_all);
Ysr = Xi_all .* conj(Xj_all);
Y2 = Ysr .* conj(Yss);
G2 = Y2 ./ (abs(Y2) + 1e-12);
end

function Xall = allpass_component_local(X)
Nfft = numel(X);
logmag = log(abs(X) + 1e-12);
c = real(ifft(logmag));
cmin = zeros(size(c));
cmin(1) = c(1);
if mod(Nfft, 2) == 0
    cmin(2:Nfft/2) = 2 * c(2:Nfft/2);
    cmin(Nfft/2 + 1) = c(Nfft/2 + 1);
else
    cmin(2:(Nfft+1)/2) = 2 * c(2:(Nfft+1)/2);
end
Xmin = exp(fft(cmin));
Xall = X ./ (Xmin + 1e-12);
end

function [az_list, el_list, score_list] = topk_candidates_local(spec, az_grid, el_grid, cfg)
flat = spec(:);
[vals, idx] = sort(flat, 'descend');
K = min(cfg.topK_candidates, numel(vals));
az_list = nan(K, 1);
el_list = nan(K, 1);
score_list = nan(K, 1);

picked = 0;
for n = 1:numel(vals)
    [ia, ie] = ind2sub(size(spec), idx(n));
    az = az_grid(ia);
    el = el_grid(ie);
    if picked == 0
        picked = 1;
        az_list(picked) = az;
        el_list(picked) = el;
        score_list(picked) = vals(n);
    else
        keep = true;
        for p = 1:picked
            da = abs(rad2deg(wrap_to_pi_local(az - az_list(p))));
            de = abs(rad2deg(el - el_list(p)));
            if da < cfg.cand_min_sep_deg && de < 10
                keep = false;
                break;
            end
        end
        if keep
            picked = picked + 1;
            az_list(picked) = az;
            el_list(picked) = el;
            score_list(picked) = vals(n);
        end
    end
    if picked >= K
        break;
    end
end

az_list = az_list(1:picked);
el_list = el_list(1:picked);
score_list = score_list(1:picked);
end

function score_out = apply_subband_consistency_local(cand_az, cand_el, cand_score, X, fs, r, pairs, pair_w, cfg, maxlag, c)
score_out = cand_score;
bands = get_cfg_local(cfg, 'subband_edges_hz', [200 1000; 1000 2000; 2000 3000]);
if isempty(bands) || size(bands,2) ~= 2
    return;
end
Nb = size(bands, 1);
if Nb < 2
    return;
end

Nfft = size(X, 1);
f = (0:Nfft-1).' * (fs / Nfft);
P = size(pairs, 1);
K = numel(cand_az);
Bscore = zeros(K, Nb);
for b = 1:Nb
    low = bands(b,1);
    high = bands(b,2);
    mask = (f >= low) & (f <= high);
    mask(1) = false;
    gcc = zeros(2 * maxlag + 1, P);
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

    for k = 1:K
        u = [cos(cand_el(k)) * cos(cand_az(k)); cos(cand_el(k)) * sin(cand_az(k)); sin(cand_el(k))];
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
        Bscore(k, b) = s;
    end
end

for k = 1:K
    v = Bscore(k, :);
    v = v - min(v);
    if max(v) > 0
        v = v / max(v);
    end
    penalty = std(v);
    lambda = get_cfg_local(cfg, 'subband_consistency_lambda', 0.35);
    score_out(k) = cand_score(k) * exp(-lambda * penalty);
end
end

function coh_spec = compute_subband_coherence_spec_local(spec, az_grid, el_grid, X, fs, r, pairs, pair_w, cfg, maxlag, c)
bands = get_cfg_local(cfg, 'subband_edges_hz', [200 1000; 1000 2000; 2000 3000]);
Nb = size(bands, 1);
coh_spec = spec;
if Nb < 2
    return;
end

Nfft = size(X, 1);
f = (0:Nfft-1).' * (fs / Nfft);
P = size(pairs, 1);
Na = numel(az_grid);
Ne = numel(el_grid);
Bspec = zeros(Na, Ne, Nb);

for b = 1:Nb
    low = bands(b, 1);
    high = bands(b, 2);
    mask = (f >= low) & (f <= high);
    mask(1) = false;
    gcc = zeros(2 * maxlag + 1, P);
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
            Bspec(ia, ie, b) = s;
        end
    end
end

lambda = get_cfg_local(cfg, 'subband_consistency_lambda', 0.35);
for ie = 1:Ne
    for ia = 1:Na
        v = squeeze(Bspec(ia, ie, :)).';
        v = v - min(v);
        if max(v) > 0
            v = v / max(v);
        end
        penalty = std(v);
        coh_spec(ia, ie) = spec(ia, ie) * exp(-lambda * penalty);
    end
end
end

function dpd_mask = compute_dpd_mask_local(X, fmask_base, cfg)
% Simple direct-path-dominance proxy based on cross-channel phase consistency.
F = size(X, 1);
M = size(X, 2);
dpd_mask = false(F, 1);
idx = find(fmask_base);
for ii = 1:numel(idx)
    k = idx(ii);
    ref = angle(X(k, 1));
    ph = zeros(M, 1);
    for m = 1:M
        ph(m) = angle(X(k, m)) - ref;
    end
    metric = abs(mean(exp(1j * ph)));
    dpd_mask(k) = metric >= get_cfg_local(cfg, 'dpd_threshold', 0.65);
end
end

function pw = mcc_pair_weights_local(X, fmask, pairs)
% MCC-PHAT inspired pair weighting via dominant eigenvector of PHAT-CSDM.
M = size(X, 2);
R = zeros(M, M);
idx = find(fmask);
if isempty(idx)
    pw = ones(size(pairs, 1), 1);
    return;
end
for ii = 1:numel(idx)
    k = idx(ii);
    x = X(k, :).';
    x = x ./ max(abs(x), 1e-12);
    R = R + (x * x');
end
R = R / max(numel(idx), 1);
[V, D] = eig((R + R') / 2);
[~, id] = max(real(diag(D)));
u = abs(V(:, id));
u = u / max(mean(u), 1e-12);
pw = zeros(size(pairs, 1), 1);
for p = 1:size(pairs, 1)
    i = pairs(p, 1);
    j = pairs(p, 2);
    pw(p) = sqrt(u(i) * u(j));
end
pw = pw / max(mean(pw), 1e-12);
end

function spec = compute_srp_spec_local(X, fs, r, cfg, az_grid, el_grid, fmask, pairs, pair_w, maxlag, c)
Nfft = size(X, 1);
P = size(pairs, 1);
Ng = 2 * maxlag + 1;
gcc = zeros(Ng, P);
for p = 1:P
    i = pairs(p, 1);
    j = pairs(p, 2);
    if get_cfg_local(cfg, 'use_qgcc2', false)
        Gij = secondary_gcc_spectrum_local(X(:, i), X(:, j), cfg);
    else
        Gij = X(:, i) .* conj(X(:, j));
        beta = cfg.phat_beta;
        Gij = Gij ./ max(abs(Gij) .^ beta, 1e-12);
    end
    Gij(~fmask) = 0;
    cc = real(ifft(Gij, Nfft));
    cc = [cc(end-maxlag+1:end); cc(1:maxlag+1)];
    gcc(:, p) = pair_w(p) * cc;
end

Na = numel(az_grid);
Ne = numel(el_grid);
spec = zeros(Na, Ne);
for ie = 1:Ne
    el = el_grid(ie);
    ce = cos(el);
    se = sin(el);
    for ia = 1:Na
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

function spec = compute_mvdr_spec_local(X, fs, r, cfg, az_grid, el_grid, fmask)
M = size(X, 2);
Nfft = size(X, 1);
f = (0:Nfft-1).' * (fs / Nfft);
idx = find(fmask);
if isempty(idx)
    spec = zeros(numel(az_grid), numel(el_grid));
    return;
end
f0 = get_cfg_local(cfg, 'mvdr_f0_hz', 1500);
[~, k0] = min(abs(f - f0));
if ~fmask(k0)
    [~, id] = min(abs(idx - k0));
    k0 = idx(id);
end

x = X(k0, :).';
R = (x * x');
R = (R + R') / 2;
dl = get_cfg_local(cfg, 'mvdr_diag_load', 1e-3);
R = R + dl * trace(R) / max(M, 1) * eye(M);
Ri = pinv(R);
c = get_cfg_local(cfg, 'c', 343);
kappa = 2 * pi * f(k0) / c;

Na = numel(az_grid);
Ne = numel(el_grid);
spec = zeros(Na, Ne);
for ie = 1:Ne
    el = el_grid(ie);
    ce = cos(el);
    se = sin(el);
    for ia = 1:Na
        az = az_grid(ia);
        u = [ce * cos(az); ce * sin(az); se];
        a = exp(-1j * kappa * (r.' * u));
        denom = real(a' * Ri * a);
        spec(ia, ie) = 1 / max(denom, 1e-9);
    end
end
spec = normalize_spec_local(spec);
end

function s = normalize_spec_local(s)
s = real(s);
s(~isfinite(s)) = 0;
mn = min(s(:));
mx = max(s(:));
if mx > mn
    s = (s - mn) / (mx - mn + 1e-12);
else
    s = zeros(size(s));
end
end

function spec = compute_phase_coherence_spec_local(X, fs, r, cfg, az_grid, el_grid, fmask, pairs, pair_w, c)
% SRP-PHC style phase-coherence scan:
% for each candidate direction, score multi-pair phase alignment consistency.
Nfft = size(X, 1);
f = (0:Nfft-1).' * (fs / Nfft);
fid = find(fmask);
if isempty(fid)
    spec = zeros(numel(az_grid), numel(el_grid));
    return;
end

P = size(pairs, 1);
Na = numel(az_grid);
Ne = numel(el_grid);
spec = zeros(Na, Ne);

pow_pair = get_cfg_local(cfg, 'phase_coh_pair_power', 1.0);
w = pair_w(:) .^ pow_pair;
w = w / max(mean(w), 1e-12);

for ie = 1:Ne
    el = el_grid(ie);
    ce = cos(el);
    se = sin(el);
    for ia = 1:Na
        az = az_grid(ia);
        u = [ce * cos(az); ce * sin(az); se];
        s = 0;
        for p = 1:P
            i = pairs(p, 1);
            j = pairs(p, 2);
            dt = -((r(:, i) - r(:, j)).' * u) / c;
            ph = angle(X(fid, i) .* conj(X(fid, j))) + 2 * pi * f(fid) * dt;
            coh = abs(mean(exp(1j * ph)));
            s = s + w(p) * coh;
        end
        spec(ia, ie) = s;
    end
end

if max(spec(:)) > min(spec(:))
    spec = (spec - min(spec(:))) / (max(spec(:)) - min(spec(:)) + 1e-12);
end
end

function spec = compute_ss_music_spec_local(X, fs, r, cfg, az_grid, el_grid, fmask)
% Spatial-smoothing MUSIC (lightweight wideband approximation).
M = size(X, 2);
L = min(get_cfg_local(cfg, 'ss_music_subarray_len', 8), M);
step = max(1, get_cfg_local(cfg, 'ss_music_subarray_step', 1));
if L < 3
    spec = zeros(numel(az_grid), numel(el_grid));
    return;
end

sub_starts = 1:step:(M - L + 1);
if isempty(sub_starts)
    sub_starts = 1;
end
f0 = get_cfg_local(cfg, 'ss_music_f0_hz', 1500);
Nfft = size(X, 1);
f = (0:Nfft-1).' * (fs / Nfft);
[~, k0] = min(abs(f - f0));
if ~fmask(k0)
    idx = find(fmask);
    if isempty(idx)
        spec = zeros(numel(az_grid), numel(el_grid));
        return;
    end
    [~, ii] = min(abs(idx - k0));
    k0 = idx(ii);
end

R = zeros(L, L);
for s = sub_starts
    ids = s:(s + L - 1);
    x = X(k0, ids).';
    R = R + (x * x');
end
R = R / numel(sub_starts);
R = (R + R') / 2;
[V, D] = eig(R);
[evals, ord] = sort(real(diag(D)), 'descend');
V = V(:, ord);
nsrc = max(1, min(get_cfg_local(cfg, 'ss_music_num_src', 1), L - 1));
En = V(:, nsrc + 1:end);

sub_center = sub_starts(1) + floor((L - 1) / 2);
ids0 = sub_center + (0:(L - 1));
ids0 = min(ids0, M);
rsub = r(:, ids0);

c = get_cfg_local(cfg, 'c', 343);
kappa = 2 * pi * f(k0) / c;
Na = numel(az_grid);
Ne = numel(el_grid);
spec = zeros(Na, Ne);
for ie = 1:Ne
    el = el_grid(ie);
    ce = cos(el);
    se = sin(el);
    for ia = 1:Na
        az = az_grid(ia);
        u = [ce * cos(az); ce * sin(az); se];
        a = exp(-1j * kappa * (rsub.' * u));
        denom = real(a' * (En * En') * a);
        spec(ia, ie) = 1 / max(denom, 1e-9);
    end
end
if max(spec(:)) > 0
    spec = spec / max(spec(:));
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
