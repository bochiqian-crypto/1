function run_baseline_music_sap()
% run_baseline_music_sap
% Run official sap_locata_io MUSIC baseline on LOCATA task3/dicit.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));
addpath(fullfile(root_dir, 'configs', 'eval'));
addpath(fullfile(root_dir, 'sap_locata_io-master'));
addpath(fullfile(root_dir, 'sap_locata_io-master', 'utils'));

data_cfg = locata_main();
eval_cfg = default_eval();
opts = init();

index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);

out_pred_dir = fullfile(root_dir, 'results', 'predictions', 'music_sap');
out_metric_dir = fullfile(root_dir, 'results', 'metrics', 'music_sap');
if exist(out_pred_dir, 'dir') ~= 7, mkdir(out_pred_dir); end
if exist(out_metric_dir, 'dir') ~= 7, mkdir(out_metric_dir); end

metric_rows = cell(height(T), 5);
for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    array_path = seq.meta.array_path;
    array_name = seq.meta.array_name;
    source_name = seq.meta.source_name;

    [audio_array, ~, position_array, position_source, required_time] = load_data(array_path, 1);
    truth = get_truth(array_name, position_array, position_source, required_time, 1);

    in_localization = struct();
    in_localization.numMics = size(position_array.data.(array_name).mic, 3);
    in_localization.y = audio_array.data.(array_name)'; % official interface
    in_localization.fs = audio_array.fs;
    ts = elapsed_time(required_time.time);
    in_localization.timestamps = ts(find(required_time.valid_flag));
    in_localization.time = required_time.time(:, find(required_time.valid_flag));
    in_localization.array = truth.array;
    in_localization.array_name = array_name;
    in_localization.mic_geom = truth.array.mic;

    out = MUSIC(in_localization, opts);
    az_loc = out.source(1).azimuth(:);
    if isfield(out.source(1), 'elevation') && ~isempty(out.source(1).elevation)
        el_loc = out.source(1).elevation(:);
    else
        el_loc = nan(size(az_loc));
    end

    % LOCATA convention -> tracker convention
    pred_az = wrap_to_pi_local(az_loc + pi/2);
    pred_el = (pi/2) - el_loc;

    result = struct();
    result.sequence_id = char(T.sequence_id(i));
    result.method_name = 'music_sap';
    result.timestamps = seq.timestamps;
    result.pred = struct('azimuth', pred_az, 'elevation', pred_el);
    result.valid_mask = isfinite(pred_az);
    result.config = struct('opts', opts);

    pred_file = fullfile(out_pred_dir, [char(T.sequence_id(i)) '_music_sap.mat']);
    save_sequence_result(pred_file, result);

    metrics = evaluate_sequence(result, seq, eval_cfg);
    metric_rows{i, 1} = string(metrics.sequence_id);
    metric_rows{i, 2} = string(metrics.method_name);
    metric_rows{i, 3} = metrics.mae;
    metric_rows{i, 4} = metrics.rmse;
    metric_rows{i, 5} = metrics.n_valid;
    fprintf('MUSIC on %s | MAE=%.3f deg | RMSE=%.3f deg | valid=%d\n', ...
        metrics.sequence_id, metrics.mae, metrics.rmse, metrics.n_valid);
end

M = cell2table(metric_rows, 'VariableNames', {'sequence_id', 'method_name', 'mae_deg', 'rmse_deg', 'n_valid'});
metric_file = fullfile(out_metric_dir, 'music_sap_metrics.csv');
writetable(M, metric_file);
fprintf('Saved MUSIC metrics: %s\n', metric_file);
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2*pi) - pi;
end
