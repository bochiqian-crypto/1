function cfg = kf_default()
% kf_default
% Placeholder tracker config for a fixed-R Kalman baseline.

cfg = struct();
cfg.Q_base = 1e-2;
cfg.R_base = 25;
cfg.innovation_gate = 3.0;
cfg.state_init_var = 10;
end
