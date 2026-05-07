% One-click runner for LOCATA dev Task 3 baseline (MUSIC) on DICIT array.
% Usage: open this file in MATLAB, set paths below, then run.

% Path to LOCATA dev root directory (must contain task1...task6 folders)
data_dir = 'E:\locata1\dev\dev';

% Path to save results
results_dir = 'D:\LOCATA_results';

% 1 = dev set, 0 = eval set
is_dev = 1;

% Run only DICIT + Task 3
arrays = {'dicit'};
tasks = [3];

% Optional quick sanity checks
assert(exist(data_dir, 'dir') == 7, 'data_dir does not exist');
assert(~isempty(dir(fullfile(data_dir, 'task*'))), 'No task folders found in data_dir');

main(data_dir, results_dir, is_dev, arrays, tasks);

