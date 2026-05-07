function plot_recording2_error_timeline()
% plot_recording2_error_timeline
% Plot frame-level azimuth tracks and absolute error on recording2_dicit.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));

index_file = fullfile(root_dir, 'data', 'index', 'sequence_index.csv');
T = load_sequence_index(index_file);
T = T(contains(lower(T.sequence_id), 'recording2_dicit'), :);
if isempty(T)
    error('recording2_dicit not found in sequence index.');
end

seq = load_sequence(char(T.prepared_file(1)));
gt_deg = wrap_to_180_local(rad2deg(seq.gt.azimuth(:)));
tsec = seq.timestamps(:);

methods = { ...
    struct('tag', 'raw_srp_beta07_ab_base', 'label', 'Base beta07', 'color', [0.10 0.35 0.85]), ...
    struct('tag', 'raw_srp_beta07_subband_coh_tdr_v1', 'label', 'Subband+TDR', 'color', [0.90 0.25 0.10]), ...
    struct('tag', 'raw_srp_beta07_subband_coh_tdr_reset_v1', 'label', 'Subband+TDR+Reset', 'color', [0.12 0.65 0.30]), ...
    struct('tag', 'raw_srp_beta07_subband_coh_viterbi_v1', 'label', 'Subband+Viterbi', 'color', [0.60 0.20 0.80]), ...
    struct('tag', 'raw_srp_beta07_subband_coh_viterbi_w0_v1', 'label', 'Subband+Viterbi(w0)', 'color', [0.95 0.60 0.10]) ...
    };

rows = {};
r = 0;
fig = figure('Visible', 'off', 'Position', [120, 80, 1500, 760]);
tiledlayout(2, 1, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
plot(tsec, gt_deg, 'k-', 'LineWidth', 1.3);
hold on;
leg = {'GT'};

nexttile;
hold on;

for i = 1:numel(methods)
    m = methods{i};
    pred_file = fullfile(root_dir, 'results', 'predictions', m.tag, [char(T.sequence_id(1)) '_' m.tag '.mat']);
    if exist(pred_file, 'file') ~= 2
        warning('Missing prediction file: %s', pred_file);
        continue;
    end
    S = load(pred_file, 'result');
    pred_deg = wrap_to_180_local(rad2deg(S.result.pred.azimuth(:)));
    valid = isfinite(pred_deg) & isfinite(gt_deg);
    err = abs(wrap_to_180_local(pred_deg - gt_deg));

    nexttile(1);
    plot(tsec(valid), pred_deg(valid), '-', 'LineWidth', 0.9, 'Color', m.color);
    leg{end+1} = m.label; %#ok<AGROW>

    nexttile(2);
    plot(tsec(valid), err(valid), '-', 'LineWidth', 0.9, 'Color', m.color);

    rv = err(valid);
    r = r + 1;
    rows{r,1} = string(m.tag); %#ok<AGROW>
    rows{r,2} = string(m.label); %#ok<AGROW>
    rows{r,3} = mean(rv, 'omitnan'); %#ok<AGROW>
    rows{r,4} = sqrt(mean(rv.^2, 'omitnan')); %#ok<AGROW>
    rows{r,5} = prctile(rv, 50); %#ok<AGROW>
    rows{r,6} = prctile(rv, 90); %#ok<AGROW>
    rows{r,7} = prctile(rv, 95); %#ok<AGROW>
    rows{r,8} = mean(rv > 30, 'omitnan'); %#ok<AGROW>
    rows{r,9} = mean(rv > 60, 'omitnan'); %#ok<AGROW>
    rows{r,10} = max_run_length_local(rv > 30); %#ok<AGROW>
end

nexttile(1);
grid on;
xlabel('Time (s)');
ylabel('Azimuth (deg)');
title('recording2_dicit: GT vs Prediction (Frame-wise)');
legend(leg, 'Location', 'best');

nexttile(2);
yline(30, '--', 'Color', [0.3 0.3 0.3], 'LineWidth', 1.0);
yline(60, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
grid on;
xlabel('Time (s)');
ylabel('|Azimuth Error| (deg)');
title('recording2_dicit: Frame-wise Absolute Error');

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics', 'timelines');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
out_png = fullfile(out_dir, 'recording2_base_vs_coh_tdr_reset_viterbi_w0_timeline.png');
saveas(fig, out_png);
close(fig);

% Zoom-in on the critical interval where false-track lock usually appears.
t0 = 8.0;
t1 = 13.0;
fz = figure('Visible', 'off', 'Position', [140, 100, 1500, 760]);
tiledlayout(2, 1, 'Padding', 'compact', 'TileSpacing', 'compact');
nexttile;
plot(tsec, gt_deg, 'k-', 'LineWidth', 1.3);
hold on;
legz = {'GT'};
nexttile;
hold on;
for i = 1:numel(methods)
    m = methods{i};
    pred_file = fullfile(root_dir, 'results', 'predictions', m.tag, [char(T.sequence_id(1)) '_' m.tag '.mat']);
    if exist(pred_file, 'file') ~= 2
        continue;
    end
    S = load(pred_file, 'result');
    pred_deg = wrap_to_180_local(rad2deg(S.result.pred.azimuth(:)));
    valid = isfinite(pred_deg) & isfinite(gt_deg);
    err = abs(wrap_to_180_local(pred_deg - gt_deg));
    win = valid & tsec >= t0 & tsec <= t1;
    nexttile(1);
    plot(tsec(win), pred_deg(win), '-', 'LineWidth', 1.0, 'Color', m.color);
    legz{end+1} = m.label; %#ok<AGROW>
    nexttile(2);
    plot(tsec(win), err(win), '-', 'LineWidth', 1.0, 'Color', m.color);
end
nexttile(1);
grid on;
xlabel('Time (s)');
ylabel('Azimuth (deg)');
title(sprintf('recording2_dicit Zoom %.1f-%.1fs: GT vs Prediction', t0, t1));
legend(legz, 'Location', 'best');
nexttile(2);
yline(30, '--', 'Color', [0.3 0.3 0.3], 'LineWidth', 1.0);
yline(60, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
grid on;
xlabel('Time (s)');
ylabel('|Azimuth Error| (deg)');
title(sprintf('recording2_dicit Zoom %.1f-%.1fs: Frame-wise Absolute Error', t0, t1));
out_zoom = fullfile(out_dir, 'recording2_base_vs_coh_tdr_reset_viterbi_w0_timeline_zoom_8_13s.png');
saveas(fz, out_zoom);
close(fz);

if ~isempty(rows)
    R = cell2table(rows, 'VariableNames', ...
        {'tag','label','mae_deg','rmse_deg','p50_deg','p90_deg','p95_deg','ratio_gt30','ratio_gt60','max_run_gt30_frames'});
    out_csv = fullfile(out_dir, 'recording2_base_vs_coh_tdr_reset_viterbi_w0_stats.csv');
    writetable(R, out_csv);
    disp(R);
    fprintf('Saved: %s\n', out_csv);
end
fprintf('Saved: %s\n', out_png);
fprintf('Saved: %s\n', out_zoom);
end

function y = wrap_to_180_local(x)
y = mod(x + 180, 360) - 180;
end

function m = max_run_length_local(mask)
if isempty(mask)
    m = 0;
    return;
end
d = diff([false; mask(:); false]);
st = find(d == 1);
ed = find(d == -1) - 1;
if isempty(st)
    m = 0;
else
    m = max(ed - st + 1);
end
end
