function state_upd = robust_kalman_update(state_pred, obs_selected, quality, cfg)
% robust_kalman_update
% Adaptive-R Kalman update with innovation gating.

state_upd = state_pred;
state_upd.obs_selected = obs_selected;
state_upd.quality = quality;
state_upd.R_t = adapt_measurement_noise(quality, cfg);
state_upd.accept_flag = false;
state_upd.innovation = NaN;

if ~isfield(obs_selected, 'azimuth') || ~isfinite(obs_selected.azimuth)
    return;
end

if quality.q < cfg.low_conf_skip_threshold
    return;
end

H = [1 0];
z = obs_selected.azimuth;
z_hat = H * state_pred.x;
inn = wrap_to_pi_local(z - z_hat);
R_use = state_upd.R_t;

S = H * state_pred.P * H' + R_use;
gate = cfg.innovation_gate * sqrt(max(S, eps));

if abs(inn) > gate
    if quality.q < 0.5
        return;
    end
    R_use = 4 * R_use;
    S = H * state_pred.P * H' + R_use;
end

K = (state_pred.P * H') / S;
x_upd = state_pred.x + K * inn;
P_upd = (eye(2) - K * H) * state_pred.P;
x_upd(1) = wrap_to_pi_local(x_upd(1));

state_upd.x = x_upd;
state_upd.P = P_upd;
state_upd.R_t = R_use;
state_upd.accept_flag = true;
state_upd.innovation = inn;
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2 * pi) - pi;
end
