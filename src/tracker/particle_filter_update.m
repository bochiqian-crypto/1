function state_upd = particle_filter_update(state_pred, obs, cfg)
% particle_filter_update
% Bootstrap particle filter update for azimuth tracking.
%
% Required fields in state_pred:
%   particles_az  [Np x 1] azimuth particles (rad)
%   particles_v   [Np x 1] angular velocity particles (rad/s)
%   w             [Np x 1] normalized weights
%
% Required fields in obs:
%   cand_az       [K x 1] candidate azimuths (rad)
%   cand_score    [K x 1] candidate scores (arbitrary scale)
%
% Required fields in cfg:
%   pf_num_particles
%   pf_proc_az_std
%   pf_proc_v_std
%   pf_like_kappa
%   pf_min_weight
%   pf_resample_neff_ratio

state_upd = state_pred;

az = state_pred.particles_az(:);
v = state_pred.particles_v(:);
w = state_pred.w(:);
Np = numel(az);

% Propagation.
dt = cfg.dt;
az = wrap_to_pi_local(az + dt * v + cfg.pf_proc_az_std * randn(Np, 1));
v = v + cfg.pf_proc_v_std * randn(Np, 1);

% Measurement update.
if ~isfield(obs, 'cand_az') || isempty(obs.cand_az) || ~isfield(obs, 'cand_score') || isempty(obs.cand_score)
    like = ones(Np, 1);
else
    cand_az = obs.cand_az(:);
    cand_score = obs.cand_score(:);
    cand_score = cand_score - min(cand_score);
    if max(cand_score) > 0
        cand_score = cand_score ./ max(cand_score);
    end
    cand_w = exp(cfg.pf_score_temp * cand_score);
    cand_w = cand_w / max(sum(cand_w), eps);

    like = zeros(Np, 1);
    for k = 1:numel(cand_az)
        d = wrap_to_pi_local(az - cand_az(k));
        % Von-Mises-like kernel.
        like = like + cand_w(k) .* exp(cfg.pf_like_kappa * (cos(d) - 1));
    end
end

like = max(like, cfg.pf_min_weight);
w = w .* like;
w = w / max(sum(w), eps);

% Degeneracy check and systematic resampling.
neff = 1 / max(sum(w .^ 2), eps);
if neff < cfg.pf_resample_neff_ratio * Np
    idx = systematic_resample_local(w);
    az = az(idx);
    v = v(idx);
    w = ones(Np, 1) / Np;
end

% Circular mean state estimate.
mu_az = atan2(sum(w .* sin(az)), sum(w .* cos(az)));
mu_v = sum(w .* v);

state_upd.particles_az = az;
state_upd.particles_v = v;
state_upd.w = w;
state_upd.x = [mu_az; mu_v];
state_upd.neff = neff;
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2 * pi) - pi;
end

function idx = systematic_resample_local(w)
N = numel(w);
edges = min([0; cumsum(w)], 1);
edges(end) = 1;
u1 = rand / N;
u = u1 + (0:(N-1))' / N;
idx = zeros(N, 1);
j = 1;
for i = 1:N
    while u(i) > edges(j+1)
        j = j + 1;
    end
    idx(i) = j;
end
end
