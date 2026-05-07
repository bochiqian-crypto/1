function cfg = pf_default()
% pf_default
% Particle-filter config used for LOCATA Task3 single-source tracking.

cfg = struct();
cfg.state_init_var = deg2rad(45)^2;
cfg.dt = 0.01; % overwritten at runtime by timestamp delta

cfg.pf_num_particles = 400;
cfg.pf_proc_az_std = deg2rad(1.8);
cfg.pf_proc_v_std = deg2rad(8.0);
cfg.pf_like_kappa = 22.0;
cfg.pf_score_temp = 2.2;
cfg.pf_min_weight = 1e-9;
cfg.pf_resample_neff_ratio = 0.45;

end

