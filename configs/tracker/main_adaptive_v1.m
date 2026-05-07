function cfg = main_adaptive_v1()
% main_adaptive_v1
% Placeholder tracker config for the adaptive main method.

cfg = struct();
cfg.Q_base = 1e-2;
cfg.R_min = 9;
cfg.R_max = 144;
cfg.adaptive_gamma = 1.5;
cfg.innovation_gate = 3.0;
cfg.switch_penalty = 0.5;
cfg.switch_support_len = 2;
cfg.low_conf_skip_threshold = 0.2;
cfg.state_init_var = deg2rad(45)^2;
cfg.innovation_sigma_ref = deg2rad(60);
cfg.conf_margin_ref = 0.08;
cfg.var_deg2_ref = 120;
cfg.var_gain = 0.8;
end
