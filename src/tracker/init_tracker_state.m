function state = init_tracker_state(cfg)
% init_tracker_state
% Placeholder tracker state initializer.

state = struct();
state.x = [0; 0];
state.P = eye(2) * cfg.state_init_var;
state.history = struct();
end
