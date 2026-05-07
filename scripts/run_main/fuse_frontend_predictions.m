function fuse_frontend_predictions(raw_tag, nn_tag, out_tag, conf_th)
% fuse_frontend_predictions
% Build a robust hybrid frontend by confidence-gated fusion:
% - Use NN observation when confidence >= conf_th
% - Otherwise fallback to raw observation

if nargin < 1 || isempty(raw_tag), raw_tag = 'raw_srp'; end
if nargin < 2 || isempty(nn_tag), nn_tag = 'nn_srp_e03'; end
if nargin < 3 || isempty(out_tag), out_tag = 'hybrid_raw_nn'; end
if nargin < 4 || isempty(conf_th), conf_th = 0.45; end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));

data_cfg = locata_main();
index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);
if isempty(T)
    error('No LOCATA dicit sequences found in index.');
end

raw_dir = fullfile(root_dir, 'results', 'predictions', raw_tag);
nn_dir = fullfile(root_dir, 'results', 'predictions', nn_tag);
out_dir = fullfile(root_dir, 'results', 'predictions', out_tag);
if exist(out_dir, 'dir') ~= 7, mkdir(out_dir); end

for i = 1:height(T)
    seq_id = char(T.sequence_id(i));
    f_raw = fullfile(raw_dir, [seq_id '_' raw_tag '.mat']);
    f_nn = fullfile(nn_dir, [seq_id '_' nn_tag '.mat']);
    if exist(f_raw, 'file') ~= 2 || exist(f_nn, 'file') ~= 2
        warning('Skip %s due to missing input files.', seq_id);
        continue;
    end
    A = load(f_raw, 'result');
    B = load(f_nn, 'result');
    r = A.result.pred;
    n = B.result.pred;

    az_raw = r.azimuth(:);
    el_raw = r.elevation(:);
    sc_raw = get_field_local(r, 'score', nan(size(az_raw)));

    az_nn = n.azimuth(:);
    el_nn = n.elevation(:);
    sc_nn = get_field_local(n, 'conf_peak', get_field_local(n, 'score', nan(size(az_nn))));
    mg_nn = get_field_local(n, 'conf_margin', nan(size(az_nn)));
    vr_nn = get_field_local(n, 'angle_var_deg2', nan(size(az_nn)));

    N = min([numel(az_raw), numel(az_nn), numel(A.result.timestamps), numel(B.result.timestamps)]);
    az_raw = az_raw(1:N); el_raw = el_raw(1:N); sc_raw = sc_raw(1:N);
    az_nn = az_nn(1:N); el_nn = el_nn(1:N); sc_nn = sc_nn(1:N);
    mg_nn = mg_nn(1:N); vr_nn = vr_nn(1:N);
    ts = A.result.timestamps(1:N);

    use_nn = isfinite(az_nn) & isfinite(sc_nn) & (sc_nn >= conf_th);
    az = az_raw; el = el_raw; sc = sc_raw;
    az(use_nn) = az_nn(use_nn);
    el(use_nn) = el_nn(use_nn);
    sc(use_nn) = sc_nn(use_nn);

    % If raw is invalid and NN is valid, force NN fallback.
    use_nn2 = ~isfinite(az) & isfinite(az_nn);
    az(use_nn2) = az_nn(use_nn2);
    el(use_nn2) = el_nn(use_nn2);
    sc(use_nn2) = sc_nn(use_nn2);

    result = struct();
    result.sequence_id = seq_id;
    result.method_name = out_tag;
    result.timestamps = ts;
    result.pred = struct( ...
        'azimuth', az, ...
        'elevation', el, ...
        'score', sc, ...
        'conf_peak', sc_nn, ...
        'conf_margin', mg_nn, ...
        'angle_var_deg2', vr_nn, ...
        'use_nn_mask', double(use_nn));
    result.config = struct('raw_tag', raw_tag, 'nn_tag', nn_tag, 'conf_th', conf_th);

    out_file = fullfile(out_dir, [seq_id '_' out_tag '.mat']);
    save_sequence_result(out_file, result);
    fprintf('Saved fused prediction: %s\n', out_file);
end
end

function v = get_field_local(s, name, default_v)
if isfield(s, name)
    v = s.(name);
else
    v = default_v;
end
end

