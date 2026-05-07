function cfg = locata_main()
% locata_main
% Placeholder config for LOCATA data preparation and loading.

cfg = struct();
cfg.dataset_name = 'locata';
cfg.raw_root = fullfile('data', 'raw', 'locata');
cfg.prepared_root = fullfile('data', 'prepared', 'locata');
cfg.index_file = fullfile('data', 'index', 'sequence_index.csv');
cfg.subset = 'dev';
cfg.task_filter = {'task3'};
cfg.array_filter = {'dicit'};
cfg.load_audio_into_memory = true;
cfg.min_valid_frames = 50;
end
