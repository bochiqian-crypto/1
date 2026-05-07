function run_main_adaptive_v1(raw_tag, out_tag)
% run_main_adaptive_v1
% Run adaptive tracking baseline on top of raw SRP observations.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));
addpath(fullfile(root_dir, 'configs', 'tracker'));
addpath(fullfile(root_dir, 'configs', 'eval'));

data_cfg = locata_main();
trk_cfg = main_adaptive_v1();
eval_cfg = default_eval();
if nargin < 1 || isempty(raw_tag)
    raw_tag_use = 'raw_srp';
else
    raw_tag_use = char(raw_tag);
end
if nargin < 2 || isempty(out_tag)
    out_tag_use = 'adaptive_v1';
else
    out_tag_use = char(out_tag);
end

index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);
if isempty(T)
    error('No LOCATA dicit sequences found in index.');
end

raw_pred_dir = fullfile(root_dir, 'results', 'predictions', raw_tag_use);
out_pred_dir = fullfile(root_dir, 'results', 'predictions', out_tag_use);
out_metric_dir = fullfile(root_dir, 'results', 'metrics', out_tag_use);
if exist(out_pred_dir, 'dir') ~= 7, mkdir(out_pred_dir); end
if exist(out_metric_dir, 'dir') ~= 7, mkdir(out_metric_dir); end

metric_rows = cell(height(T), 5);
for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    raw_file = fullfile(raw_pred_dir, [char(T.sequence_id(i)) '_' raw_tag_use '.mat']);
    if exist(raw_file, 'file') ~= 2
        error('Missing raw SRP prediction file: %s', raw_file);
    end
    S = load(raw_file, 'result');
    raw_az = S.result.pred.azimuth(:);
    if isfield(S.result.pred, 'score')
        raw_score = S.result.pred.score(:);
    else
        raw_score = nan(size(raw_az));
    end
    if isfield(S.result.pred, 'conf_peak')
        conf_peak = S.result.pred.conf_peak(:);
    else
        conf_peak = raw_score;
    end
    if isfield(S.result.pred, 'conf_margin')
        conf_margin = S.result.pred.conf_margin(:);
    else
        conf_margin = nan(size(raw_az));
    end
    if isfield(S.result.pred, 'angle_var_deg2')
        var_deg2 = S.result.pred.angle_var_deg2(:);
    else
        var_deg2 = nan(size(raw_az));
    end
    valid_mask = isfinite(raw_az);

    dt = median(diff(seq.timestamps), 'omitnan');
    k0 = find(valid_mask, 1, 'first');
    if isempty(k0)
        continue;
    end

    state = struct();
    state.x = [raw_az(k0); 0];
    state.P = diag([trk_cfg.state_init_var, deg2rad(120)^2]);

    pred_az = nan(size(raw_az));
    pred_el = nan(size(raw_az));
    innovation = nan(size(raw_az));
    q_log = nan(size(raw_az));
    rt_log = nan(size(raw_az));
    accept_log = false(size(raw_az));

    history = struct();
    history.innovation = NaN;
    for k = 1:numel(raw_az)
        state_pred = predict_state_cv(state, dt, trk_cfg);

        obs = struct('azimuth', raw_az(k));
        feat = struct('score', raw_score(k), 'conf_peak', conf_peak(k), ...
            'conf_margin', conf_margin(k), 'angle_var_deg2', var_deg2(k));
        quality = compute_observation_quality_rule(obs, feat, history, trk_cfg);
        upd = robust_kalman_update(state_pred, obs, quality, trk_cfg);
        state = upd;

        pred_az(k) = state.x(1);
        pred_el(k) = 0;
        innovation(k) = upd.innovation;
        q_log(k) = quality.q;
        rt_log(k) = upd.R_t;
        accept_log(k) = upd.accept_flag;

        history.innovation = upd.innovation;
    end

    result = struct();
    result.sequence_id = char(T.sequence_id(i));
    result.method_name = ['adaptive_v1_from_' raw_tag_use];
    result.timestamps = seq.timestamps;
    result.pred = struct('azimuth', pred_az, 'elevation', pred_el, 'innovation', innovation, ...
        'quality_q', q_log, 'R_t', rt_log, 'accept_flag', accept_log);
    result.valid_mask = valid_mask;
    result.config = struct('data', data_cfg, 'tracker', trk_cfg);

    pred_file = fullfile(out_pred_dir, [char(T.sequence_id(i)) '_' out_tag_use '.mat']);
    save_sequence_result(pred_file, result);

    metrics = evaluate_sequence(result, seq, eval_cfg);
    metric_rows{i, 1} = string(metrics.sequence_id);
    metric_rows{i, 2} = string(metrics.method_name);
    metric_rows{i, 3} = metrics.mae;
    metric_rows{i, 4} = metrics.rmse;
    metric_rows{i, 5} = metrics.n_valid;
    fprintf('Adaptive-v1 on %s | MAE=%.3f deg | RMSE=%.3f deg | valid=%d\n', ...
        metrics.sequence_id, metrics.mae, metrics.rmse, metrics.n_valid);
end

M = cell2table(metric_rows, 'VariableNames', {'sequence_id', 'method_name', 'mae_deg', 'rmse_deg', 'n_valid'});
metric_file = fullfile(out_metric_dir, [out_tag_use '_metrics.csv']);
writetable(M, metric_file);
fprintf('Saved adaptive-v1 metrics: %s\n', metric_file);
end
