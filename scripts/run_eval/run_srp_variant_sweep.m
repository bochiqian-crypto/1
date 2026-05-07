function run_srp_variant_sweep()
% run_srp_variant_sweep
% Run several SRP frontend variants on LOCATA task3/dicit and compare metrics.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'scripts')));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'frontend'));

variants = {
    struct('tag','raw_srp',           'cfg',struct('freq_low',200,'freq_high',3000,'phat_beta',1.0,'az_grid_deg',-180:4:176,'el_grid_deg',-60:4:60,'frame_stride',1)), ...
    struct('tag','raw_srp_narrow',    'cfg',struct('freq_low',800,'freq_high',1400,'phat_beta',1.0,'az_grid_deg',-180:4:176,'el_grid_deg',-60:4:60,'frame_stride',1)), ...
    struct('tag','raw_srp_beta07',    'cfg',struct('freq_low',200,'freq_high',3000,'phat_beta',0.7,'az_grid_deg',-180:4:176,'el_grid_deg',-60:4:60,'frame_stride',1))
    };

summary_rows = cell(numel(variants), 4);
for i = 1:numel(variants)
    v = variants{i};
    fprintf('\n=== Running variant: %s ===\n', v.tag);
    run_baseline_raw_srp(v.cfg, v.tag);

    metric_file = fullfile(root_dir, 'results', 'metrics', v.tag, 'raw_srp_metrics.csv');
    T = readtable(metric_file);
    summary_rows{i,1} = string(v.tag);
    summary_rows{i,2} = mean(T.mae_deg, 'omitnan');
    summary_rows{i,3} = mean(T.rmse_deg, 'omitnan');
    summary_rows{i,4} = height(T);
end

S = cell2table(summary_rows, 'VariableNames', {'variant','mean_mae_deg','mean_rmse_deg','n_sequences'});
disp(S);

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
out_file = fullfile(out_dir, 'srp_variant_sweep_summary.csv');
writetable(S, out_file);
fprintf('Saved sweep summary: %s\n', out_file);
end
