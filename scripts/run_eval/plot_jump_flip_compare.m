function plot_jump_flip_compare(method_tags, method_labels, out_subdir, out_name, cfg)
% plot_jump_flip_compare
% Compare jump/flip/recovery metrics across methods.

if nargin < 1 || isempty(method_tags)
    method_tags = {'adaptive_raw_wpe', 'adaptive_e03cand_best_safe_cand', 'adaptive_e03cand_thar_bestopt_cand'};
end
if nargin < 2 || isempty(method_labels)
    method_labels = {'Raw-best', 'NN-noTHAR', 'NN-THAR'};
end
if nargin < 3 || isempty(out_subdir), out_subdir = 'full_chain_eval'; end
if nargin < 4 || isempty(out_name), out_name = 'jump_flip_compare'; end
if nargin < 5 || isempty(cfg)
    cfg = struct();
end
cfg = fill_cfg_local(cfg);

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));
T = load_locata_dicit_index_local(root_dir);

out_dir = fullfile(root_dir, 'results', 'figures', out_subdir);
if exist(out_dir, 'dir') ~= 7, mkdir(out_dir); end

rows = cell(numel(method_tags), 6);
jump = nan(numel(method_tags),1);
flip = nan(numel(method_tags),1);
recd = nan(numel(method_tags),1);

for m = 1:numel(method_tags)
    st = collect_stability_local(root_dir, T, method_tags{m}, cfg);
    jump(m) = st.jump_rate;
    flip(m) = st.flip_rate;
    recd(m) = st.rec_delay;
    rows(m,:) = {string(method_tags{m}), string(method_labels{m}), st.jump_rate, st.flip_rate, st.rec_delay, st.n_diff};
end

f = figure('Color', 'w', 'Position', [120,120,980,420]);
tiledlayout(1,3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
bar(jump * 100.0); grid on;
set(gca, 'XTick', 1:numel(method_labels), 'XTickLabel', method_labels, 'XTickLabelRotation', 15);
ylabel('Jump Rate (%)');
title(sprintf('Jump > %.0f deg', cfg.jump_deg));

nexttile;
bar(flip * 100.0); grid on;
set(gca, 'XTick', 1:numel(method_labels), 'XTickLabel', method_labels, 'XTickLabelRotation', 15);
ylabel('Flip Rate (%)');
title(sprintf('Flip > %.0f deg (GT quiet < %.0f deg)', cfg.flip_deg, cfg.gt_quiet_deg));

nexttile;
bar(recd); grid on;
set(gca, 'XTick', 1:numel(method_labels), 'XTickLabel', method_labels, 'XTickLabelRotation', 15);
ylabel('Recovery Delay (frames)');
title('Recovery After Flip');

sgtitle('Stability Comparison (LOCATA dev/task3/dicit)');
png_file = fullfile(out_dir, [out_name '.png']);
fig_file = fullfile(out_dir, [out_name '.fig']);
saveas(f, png_file);
savefig(f, fig_file);
close(f);

S = cell2table(rows, 'VariableNames', {'method_tag','label','jump_rate','flip_rate','recovery_delay_frames','n_diff'});
csv_file = fullfile(out_dir, [out_name '.csv']);
writetable(S, csv_file);
fprintf('Saved stability figure: %s\n', png_file);
fprintf('Saved stability summary: %s\n', csv_file);
end

function cfg = fill_cfg_local(cfg)
if ~isfield(cfg, 'jump_deg'), cfg.jump_deg = 25; end
if ~isfield(cfg, 'flip_deg'), cfg.flip_deg = 90; end
if ~isfield(cfg, 'gt_quiet_deg'), cfg.gt_quiet_deg = 12; end
if ~isfield(cfg, 'recovery_good_err_deg'), cfg.recovery_good_err_deg = 10; end
if ~isfield(cfg, 'recovery_horizon'), cfg.recovery_horizon = 25; end
end

function T = load_locata_dicit_index_local(root_dir)
data_cfg = locata_main();
index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);
if isempty(T), error('No LOCATA dicit sequences found in index.'); end
end

function st = collect_stability_local(root_dir, T, method_tag, cfg)
pred_dir = fullfile(root_dir, 'results', 'predictions', method_tag);
all_jump = [];
all_flip = [];
all_rec = [];

if exist(pred_dir, 'dir') ~= 7
    st = struct('jump_rate',nan,'flip_rate',nan,'rec_delay',nan,'n_diff',0);
    return;
end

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
    az = az(v); gt = gt(v);
    if numel(az) < 3, continue; end

    err_deg = abs(rad2deg(wrap_to_pi_local(az - gt)));
    dp = abs(rad2deg(wrap_to_pi_local(diff(az))));
    dg = abs(rad2deg(wrap_to_pi_local(diff(gt))));
    jump_evt = dp > cfg.jump_deg;
    flip_evt = (dp > cfg.flip_deg) & (dg < cfg.gt_quiet_deg);
    all_jump = [all_jump; double(jump_evt(:))]; %#ok<AGROW>
    all_flip = [all_flip; double(flip_evt(:))]; %#ok<AGROW>

    bad_idx = find(flip_evt);
    if isempty(bad_idx)
        all_rec = [all_rec; 0]; %#ok<AGROW>
    else
        rec = zeros(numel(bad_idx),1);
        for k = 1:numel(bad_idx)
            s = bad_idx(k) + 1;
            rec(k) = cfg.recovery_horizon + 1;
            for d = 0:cfg.recovery_horizon
                j = s + d;
                if j > numel(err_deg), break; end
                if err_deg(j) <= cfg.recovery_good_err_deg
                    rec(k) = d;
                    break;
                end
            end
        end
        all_rec = [all_rec; rec(:)]; %#ok<AGROW>
    end
end

st = struct();
st.jump_rate = mean(all_jump, 'omitnan');
st.flip_rate = mean(all_flip, 'omitnan');
st.rec_delay = mean(all_rec, 'omitnan');
if ~isfinite(st.rec_delay), st.rec_delay = 0; end
st.n_diff = numel(all_jump);
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2*pi) - pi;
end
