function prepare_locata_sequences()
% prepare_locata_sequences
% Prepare LOCATA sequences using official sap_locata_io loaders.
% Current scope: dev/task3/dicit only.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(fullfile(root_dir, 'configs', 'data'));
addpath(fullfile(root_dir, 'sap_locata_io-master', 'utils'));

cfg = locata_main();
raw_root = fullfile(root_dir, cfg.raw_root, cfg.subset, cfg.subset);
prepared_root = fullfile(root_dir, cfg.prepared_root);
if exist(prepared_root, 'dir') ~= 7
    mkdir(prepared_root);
end

task_dirs = list_task_dirs_local(raw_root, cfg.task_filter);
saved = 0;
for i = 1:numel(task_dirs)
    rec_dirs = dir(fullfile(task_dirs{i}, 'recording*'));
    for j = 1:numel(rec_dirs)
        if ~rec_dirs(j).isdir
            continue;
        end
        rec_path = fullfile(rec_dirs(j).folder, rec_dirs(j).name);
        array_dirs = dir(rec_path);
        for k = 1:numel(array_dirs)
            if ~array_dirs(k).isdir || startsWith(array_dirs(k).name, '.')
                continue;
            end
            array_name = array_dirs(k).name;
            if ~isempty(cfg.array_filter) && ~any(strcmpi(array_name, cfg.array_filter))
                continue;
            end
            array_path = fullfile(array_dirs(k).folder, array_name);
            seq = build_locata_sequence_local(array_path, task_dirs{i}, rec_dirs(j).name, array_name, cfg);
            if isempty(seq)
                continue;
            end
            out_file = fullfile(prepared_root, [seq.meta.sequence_id '.mat']);
            save(out_file, 'seq', '-v7.3');
            fprintf('Prepared LOCATA sequence: %s\n', out_file);
            saved = saved + 1;
        end
    end
end

fprintf('Prepared %d LOCATA sequences.\n', saved);
end

function seq = build_locata_sequence_local(array_path, task_path, recording_name, array_name, cfg)
seq = [];
source_files = dir(fullfile(array_path, 'position_source_*.txt'));
if numel(source_files) ~= 1
    return;
end

audio_file = fullfile(array_path, sprintf('audio_array_%s.wav', array_name));
if exist(audio_file, 'file') ~= 2
    return;
end

source_name = erase(source_files(1).name, {'position_source_', '.txt'});

try
    [audio_array, ~, position_array, position_source, required_time] = load_data(array_path, 1);
    truth = get_truth(array_name, position_array, position_source, required_time, 1);
catch ME
    warning('Failed to load LOCATA data in %s: %s', array_path, ME.message);
    return;
end

if ~isfield(truth.source, source_name)
    return;
end

valid_mask = logical(required_time.valid_flag(:));
if sum(valid_mask) < cfg.min_valid_frames
    return;
end

% Time at required timestamps
t_req = elapsed_time(required_time.time);
t_req = t_req(valid_mask);
t_req_abs = abs_seconds_from_time_local(required_time.time(:, valid_mask));

% Audio timestamps
t_audio = elapsed_time(audio_array.time);
t_audio_abs = abs_seconds_from_time_local(audio_array.time);
t_audio_start_abs = t_audio_abs(1);

% Official truth in LOCATA convention:
% az_loc: 0 along +y, el_loc: colatitude (0 along +z)
az_loc = truth.source.(source_name).azimuth(:);
el_loc = truth.source.(source_name).elevation(:);

% Convert to tracker convention:
% az: 0 along +x, el: 0 in x-y plane
gt_az = wrap_to_pi_local(az_loc + pi/2);
gt_el = (pi/2) - el_loc;

src_pos = truth.source.(source_name).position; % 3 x Ns
source_xyz = src_pos.';

% Mic geometry per required timestamp in array frame
R_all = truth.array.rotation;   % 3 x Ns x 3
p_all = truth.array.position;   % 3 x Ns
mic_w = truth.array.mic;        % 3 x Ns x M
n_valid = size(mic_w, 2);
M = size(mic_w, 3);
mic_xyz_all = nan(n_valid, M, 3);
for n = 1:n_valid
    R = squeeze(R_all(:, n, :));
    p = p_all(:, n);
    for m = 1:M
        mic_xyz_all(n, m, :) = (R' * (mic_w(:, n, m) - p)).';
    end
end

[~, task_name] = fileparts(task_path);
seq = struct();
seq.audio_path = audio_file;
seq.audio_timestamps = t_audio(:);
seq.audio_timestamps_abs = t_audio_abs(:);
seq.fs = audioinfo(audio_file).SampleRate;
seq.timestamps = t_req(:);
seq.timestamps_abs = t_req_abs(:);
seq.timestamps_audio = t_req_abs(:) - t_audio_start_abs;
seq.array_geometry = squeeze(mic_xyz_all(1, :, :));
seq.mic_xyz_all = mic_xyz_all;
seq.gt = struct('azimuth', gt_az(:), 'elevation', gt_el(:), 'position', source_xyz);

seq.meta = struct();
seq.meta.sequence_id = sprintf('locata_%s_%s_%s_%s', cfg.subset, char(task_name), recording_name, array_name);
seq.meta.scene_id = sprintf('%s_%s_%s', char(task_name), recording_name, array_name);
seq.meta.dataset_name = 'locata';
seq.meta.split = cfg.subset;
seq.meta.difficulty = char(task_name);
seq.meta.task_name = char(task_name);
seq.meta.recording_name = recording_name;
seq.meta.array_name = array_name;
seq.meta.source_name = source_name;
seq.meta.array_path = array_path;
seq.meta.time_offset_req_to_audio_sec = t_req_abs(1) - t_audio_start_abs;
end

function task_dirs = list_task_dirs_local(raw_root, task_filter)
d = dir(fullfile(raw_root, 'task*'));
task_dirs = {};
for i = 1:numel(d)
    if ~d(i).isdir
        continue;
    end
    if ~isempty(task_filter) && ~ismember(d(i).name, task_filter)
        continue;
    end
    task_dirs{end+1} = fullfile(d(i).folder, d(i).name); %#ok<AGROW>
end
end

function t_abs = abs_seconds_from_time_local(time_mat)
v = time_mat.';
t_abs = datenum(v(:,1), v(:,2), v(:,3), v(:,4), v(:,5), v(:,6)) * 86400;
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2*pi) - pi;
end
