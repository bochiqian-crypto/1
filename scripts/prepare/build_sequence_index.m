function build_sequence_index()
% build_sequence_index
% Build a CSV index from prepared LOCATA sequence files.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
prepared_root = fullfile(root_dir, 'data', 'prepared', 'locata');
index_dir = fullfile(root_dir, 'data', 'index');
index_file = fullfile(index_dir, 'sequence_index.csv');

if exist(index_dir, 'dir') ~= 7
    mkdir(index_dir);
end

files = dir(fullfile(prepared_root, '*.mat'));
rows = cell(numel(files), 7);
for i = 1:numel(files)
    S = load(fullfile(files(i).folder, files(i).name), 'seq');
    seq = S.seq;
    rows{i, 1} = string(seq.meta.sequence_id);
    rows{i, 2} = string(seq.meta.dataset_name);
    rows{i, 3} = string(seq.meta.scene_id);
    rows{i, 4} = string(seq.meta.split);
    rows{i, 5} = string(seq.meta.difficulty);
    rows{i, 6} = double(numel(seq.timestamps));
    rows{i, 7} = string(fullfile(files(i).folder, files(i).name));
end

T = cell2table(rows, 'VariableNames', ...
    {'sequence_id', 'dataset_name', 'scene_id', 'split', 'difficulty', 'n_frames', 'prepared_file'});
writetable(T, index_file, 'Delimiter', ',');
fprintf('Saved sequence index: %s\n', index_file);
end
