function metrics = evaluate_sequence(result, seq, cfg)
% evaluate_sequence
% Placeholder sequence-level evaluation entry point.

metrics = struct();
metrics.sequence_id = seq.meta.sequence_id;
metrics.method_name = result.method_name;
metrics.cfg = cfg;
if isfield(result, 'valid_mask') && ~isempty(result.valid_mask)
    pred = result.pred.azimuth(:);
    gt = seq.gt.azimuth(:);
    m = logical(result.valid_mask(:));
    pred(~m) = NaN;
    gt(~m) = NaN;
else
    pred = result.pred.azimuth;
    gt = seq.gt.azimuth;
end
metrics.mae = compute_doa_mae(pred, gt);
metrics.rmse = compute_doa_rmse(pred, gt);
metrics.n_frames = numel(seq.gt.azimuth);
metrics.n_valid = sum(isfinite(pred) & isfinite(gt));
end
