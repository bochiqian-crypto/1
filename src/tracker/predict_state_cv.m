function state_pred = predict_state_cv(state_prev, dt, cfg)
% predict_state_cv
% Placeholder constant-velocity state prediction.

F = [1 dt; 0 1];
state_pred = struct();
state_pred.x = F * state_prev.x;
state_pred.P = F * state_prev.P * F' + eye(2) * cfg.Q_base;
end
