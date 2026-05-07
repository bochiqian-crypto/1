function state_out = handle_missing_or_lowconf_frame(state_pred, quality, cfg)
% handle_missing_or_lowconf_frame
% Placeholder fallback handler for low-confidence frames.

state_out = state_pred;
state_out.low_conf_flag = quality.q < cfg.low_conf_skip_threshold;
end
