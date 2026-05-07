function value = compute_doa_mae(pred, gt)
% compute_doa_mae
% Placeholder MAE computation.

mask = isfinite(pred) & isfinite(gt);
if ~any(mask)
    value = NaN;
    return;
end
err = wrap_to_pi_local(pred(mask) - gt(mask));
value = mean(abs(err));
value = rad2deg(value);
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2 * pi) - pi;
end
