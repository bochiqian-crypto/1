function T = load_sequence_index(index_file)
% load_sequence_index
% Load the prepared sequence index table.

opts = delimitedTextImportOptions('Delimiter', ',');
opts.VariableNames = {'sequence_id', 'dataset_name', 'scene_id', 'split', 'difficulty', 'n_frames', 'prepared_file'};
opts.VariableTypes = {'string', 'string', 'string', 'string', 'string', 'double', 'string'};
opts.DataLines = [2, Inf];
T = readtable(index_file, opts);
end
