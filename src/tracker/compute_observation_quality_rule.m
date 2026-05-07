function quality = compute_observation_quality_rule(obs, feat, history, cfg)
% compute_observation_quality_rule
% Rule-based observation quality estimation.
% Inputs can include:
%   obs.azimuth, feat.score, history.innovation.

quality = struct();
score = get_field_local(feat, 'score', 0);
conf_peak = get_field_local(feat, 'conf_peak', score);
conf_margin = get_field_local(feat, 'conf_margin', NaN);
var_deg2 = get_field_local(feat, 'angle_var_deg2', NaN);

if isfield(history, 'innovation') && isfinite(history.innovation)
    inn = abs(wrap_to_pi_local(history.innovation));
else
    inn = NaN;
end

% Score term: support both legacy score and [0,1] confidence outputs.
q_score = 0.5 + 0.5 * tanh(score / 5);
if isfinite(conf_peak)
    q_score = 0.5 * q_score + 0.5 * min(max(conf_peak, 0), 1);
end
q_score = min(max(q_score, 0), 1);

% Margin term: peak separation confidence (if provided).
if isfinite(conf_margin)
    q_margin = min(max(conf_margin / max(cfg.conf_margin_ref, 1e-6), 0), 1);
else
    q_margin = 0.5;
end

% Innovation term: small innovation -> higher confidence
if isfinite(inn)
    q_inn = exp(-inn / max(cfg.innovation_sigma_ref, 1e-6));
else
    q_inn = 0.5;
end
q_inn = min(max(q_inn, 0), 1);

% Variance term: lower angular variance -> higher confidence.
if isfinite(var_deg2)
    q_var = exp(-var_deg2 / max(cfg.var_deg2_ref, 1e-6));
else
    q_var = 0.5;
end
q_var = min(max(q_var, 0), 1);

q = 0.40 * q_score + 0.20 * q_margin + 0.25 * q_inn + 0.15 * q_var;
q = min(max(q, 0), 1);

quality.q = q;
if q < 0.33
    quality.level = 'low';
elseif q < 0.66
    quality.level = 'mid';
else
    quality.level = 'high';
end
quality.feature_vector = [];
quality.reason_flags = struct('from_score', q_score, 'from_margin', q_margin, ...
    'from_innovation', q_inn, 'from_var', q_var);
quality.obs = obs;
quality.feat = feat;
quality.history = history;
quality.cfg = cfg;
end

function v = get_field_local(s, name, default_v)
if isfield(s, name) && isfinite(s.(name))
    v = s.(name);
else
    v = default_v;
end
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2 * pi) - pi;
end
