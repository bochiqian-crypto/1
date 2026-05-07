function R_t = adapt_measurement_noise(quality, cfg)
% adapt_measurement_noise
% Confidence and uncertainty aware adaptive measurement noise mapping.

if isstruct(quality) && isfield(quality, 'q')
    q_t = quality.q;
else
    q_t = quality;
end
q_t = min(max(q_t, 0), 1);
R_q = cfg.R_min + ((1 - q_t) ^ cfg.adaptive_gamma) * (cfg.R_max - cfg.R_min);

if isstruct(quality) && isfield(quality, 'feat') && isfield(quality.feat, 'angle_var_deg2') ...
        && isfinite(quality.feat.angle_var_deg2)
    var_term = cfg.var_gain * quality.feat.angle_var_deg2;
else
    var_term = 0;
end

R_t = min(max(R_q + var_term, cfg.R_min), cfg.R_max);
end
