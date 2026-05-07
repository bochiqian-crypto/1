function state_upd = kalman_update_fixedR(state_pred, z, cfg)
% kalman_update_fixedR
% Fixed-R Kalman update for azimuth state x = [az; az_dot].

state_upd = state_pred;
state_upd.z = z;
state_upd.R = cfg.R_base;
state_upd.innovation = NaN;
state_upd.accept_flag = false;

if ~isfinite(z)
    return;
end

H = [1 0];
R = cfg.R_base;

z_hat = H * state_pred.x;
inn = wrap_to_pi_local(z - z_hat);
S = H * state_pred.P * H' + R;
K = (state_pred.P * H') / S;

x_upd = state_pred.x + K * inn;
P_upd = (eye(2) - K * H) * state_pred.P;
x_upd(1) = wrap_to_pi_local(x_upd(1));

state_upd.x = x_upd;
state_upd.P = P_upd;
state_upd.innovation = inn;
state_upd.accept_flag = true;
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2 * pi) - pi;
end
