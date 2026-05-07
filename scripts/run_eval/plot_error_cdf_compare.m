function plot_error_cdf_compare(method_tags, method_labels, out_subdir, out_name)
% plot_error_cdf_compare
% Plot absolute azimuth error CDF for multiple methods on LOCATA dev/dicit.

if nargin < 1 || isempty(method_tags)
    method_tags = {'adaptive_raw_wpe', 'adaptive_e03cand_best_safe_cand', 'adaptive_e03cand_thar_bestopt_cand'};
end
if nargin < 2 || isempty(method_labels)
    method_labels = {'Raw-best', 'NN-noTHAR', 'NN-THAR'};
end
if nargin < 3 || isempty(out_subdir)
    out_subdir = 'full_chain_eval';
end
if nargin < 4 || isempty(out_name)
    out_name = 'error_cdf_compare';
end
if numel(method_tags) ~= numel(method_labels)
    error('method_tags and method_labels must have same length.');
end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));

T = load_locata_dicit_index_local(root_dir);
out_dir = fullfile(root_dir, 'results', 'figures', out_subdir);
if exist(out_dir, 'dir') ~= 7, mkdir(out_dir); end

clr = [0.30 0.30 0.30; 0.12 0.47 0.71; 0.85 0.33 0.10; 0.47 0.67 0.19; 0.49 0.18 0.56];
f = figure('Color', 'w', 'Position', [120,120,860,520]); hold on;
rows = cell(numel(method_tags), 7);

for m = 1:numel(method_tags)
    tag = method_tags{m};
    errs = collect_err_deg_local(root_dir, T, tag);
    if isempty(errs)
        warning('No valid errors for tag=%s', tag);
        continue;
    end
    x = sort(errs(:));
    y = (1:numel(x))' / numel(x);
    c = clr(mod(m-1, size(clr,1))+1, :);
    plot(x, y, 'LineWidth', 1.8, 'Color', c);

    rows(m,:) = {string(tag), string(method_labels{m}), mean(x,'omitnan'), prctile(x,50), prctile(x,90), prctile(x,95), numel(x)};
end

xlabel('Absolute Azimuth Error (deg)');
ylabel('CDF');
title('Error CDF Comparison (LOCATA dev/task3/dicit)');
grid on;
legend(method_labels, 'Location', 'southeast');
xlim([0, max(1, xlim_max_local())]);

png_file = fullfile(out_dir, [out_name '.png']);
fig_file = fullfile(out_dir, [out_name '.fig']);
saveas(f, png_file);
savefig(f, fig_file);
close(f);

S = cell2table(rows, 'VariableNames', {'method_tag','label','mae_deg','p50_deg','p90_deg','p95_deg','n_frames'});
csv_file = fullfile(out_dir, [out_name '.csv']);
writetable(S, csv_file);
fprintf('Saved CDF figure: %s\n', png_file);
fprintf('Saved CDF summary: %s\n', csv_file);

    function xm = xlim_max_local()
        xm = 0;
        for ii = 1:numel(method_tags)
            e = collect_err_deg_local(root_dir, T, method_tags{ii});
            if ~isempty(e)
                xm = max(xm, prctile(e, 99));
            end
        end
    end
end

function T = load_locata_dicit_index_local(root_dir)
data_cfg = locata_main();
index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);
if isempty(T), error('No LOCATA dicit sequences found in index.'); end
end

function errs = collect_err_deg_local(root_dir, T, method_tag)
pred_dir = fullfile(root_dir, 'results', 'predictions', method_tag);
errs = [];
if exist(pred_dir, 'dir') ~= 7, return; end
for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    seq_id = char(T.sequence_id(i));
    f = fullfile(pred_dir, [seq_id '_' method_tag '.mat']);
    if exist(f, 'file') ~= 2, continue; end
    S = load(f, 'result');
    az = S.result.pred.azimuth(:);
    gt = seq.gt.azimuth(:);
    n = min(numel(az), numel(gt));
    az = az(1:n); gt = gt(1:n);
    v = isfinite(az) & isfinite(gt);
    e = abs(rad2deg(wrap_to_pi_local(az(v) - gt(v))));
    errs = [errs; e(:)]; %#ok<AGROW>
end
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2*pi) - pi;
end
