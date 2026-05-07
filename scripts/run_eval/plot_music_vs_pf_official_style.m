function plot_music_vs_pf_official_style(sequence_id)
% plot_music_vs_pf_official_style
% Create LOCATA-baseline-style visualizations for MUSIC baseline vs PF.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));

index_file = fullfile(root_dir, 'data', 'index', 'sequence_index.csv');
T = load_sequence_index(index_file);
T = T(contains(lower(T.sequence_id), '_dicit') & strcmpi(T.split, 'dev'), :);
if nargin >= 1 && ~isempty(sequence_id)
    T = T(strcmpi(T.sequence_id, string(sequence_id)), :);
end
if isempty(T)
    error('No matching LOCATA task3/dicit sequence found.');
end

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics', 'official_style_compare');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

for i = 1:height(T)
    seq_id = char(T.sequence_id(i));
    seq = load_sequence(char(T.prepared_file(i)));

    music_file = fullfile(root_dir, 'results', 'predictions', 'music_sap', [seq_id '_music_sap.mat']);
    pf_file = fullfile(root_dir, 'results', 'predictions', 'pf', [seq_id '_pf.mat']);
    if exist(music_file, 'file') ~= 2
        warning('Skip %s: missing %s', seq_id, music_file);
        continue;
    end
    if exist(pf_file, 'file') ~= 2
        warning('Skip %s: missing %s', seq_id, pf_file);
        continue;
    end

    Sm = load(music_file, 'result');
    Sp = load(pf_file, 'result');

    tsec = seq.timestamps(:);
    gt_deg = wrap_to_180_local(rad2deg(seq.gt.azimuth(:)));
    music_deg = wrap_to_180_local(rad2deg(Sm.result.pred.azimuth(:)));
    pf_deg = wrap_to_180_local(rad2deg(Sp.result.pred.azimuth(:)));

    valid_music = isfinite(gt_deg) & isfinite(music_deg);
    valid_pf = isfinite(gt_deg) & isfinite(pf_deg);
    err_music = abs(wrap_to_180_local(music_deg - gt_deg));
    err_pf = abs(wrap_to_180_local(pf_deg - gt_deg));
    mae_music = mean(err_music(valid_music), 'omitnan');
    mae_pf = mean(err_pf(valid_pf), 'omitnan');

    fig = figure('Visible', 'off', 'Position', [120, 80, 1500, 900]);
    tiledlayout(3, 1, 'Padding', 'compact', 'TileSpacing', 'compact');

    nexttile;
    if isfield(seq, 'audio') && ~isempty(seq.audio) && isfield(seq, 'fs') && ~isempty(seq.fs)
        ta = (0:size(seq.audio, 1) - 1).' / seq.fs;
        valid_audio = ta <= tsec(end);
        plot(ta(valid_audio), seq.audio(valid_audio, 1), 'k-');
        ylabel('Amplitude');
    else
        text(0.5, 0.5, 'Audio unavailable in prepared data', ...
            'HorizontalAlignment', 'center', 'Units', 'normalized');
        axis off;
    end
    grid on;
    xlim([0, tsec(end)]);
    title(sprintf('%s | LOCATA-style: MUSIC baseline vs PF', seq_id), 'Interpreter', 'none');

    nexttile;
    hold on;
    plot(tsec(valid_music), music_deg(valid_music), 'bo', 'MarkerSize', 2.5);
    plot(tsec(valid_pf), pf_deg(valid_pf), 'go', 'MarkerSize', 2.5);
    plot(tsec, gt_deg, 'rx', 'MarkerSize', 2.5);
    hold off;
    grid on;
    axis([0, tsec(end), -180, 180]);
    xlabel('Time, t, [s]');
    ylabel('Azimuth [deg]');
    legend({sprintf('MUSIC (MAE %.2f deg)', mae_music), ...
            sprintf('PF (MAE %.2f deg)', mae_pf), ...
            'ground truth'}, ...
            'Location', 'northeast');

    nexttile;
    hold on;
    plot(tsec(valid_music), err_music(valid_music), '-', 'Color', [0 0.4470 0.7410], 'LineWidth', 1.0);
    plot(tsec(valid_pf), err_pf(valid_pf), '-', 'Color', [0.18 0.62 0.17], 'LineWidth', 1.0);
    yline(30, '--', 'Color', [0.3 0.3 0.3], 'LineWidth', 1.0);
    yline(60, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
    hold off;
    grid on;
    xlim([0, tsec(end)]);
    xlabel('Time, t, [s]');
    ylabel('|Error| [deg]');
    legend({'MUSIC error', 'PF error', '30 deg', '60 deg'}, 'Location', 'northeast');

    out_png = fullfile(out_dir, [seq_id '_music_vs_pf_official_style.png']);
    out_fig = fullfile(out_dir, [seq_id '_music_vs_pf_official_style.fig']);
    saveas(fig, out_png);
    saveas(fig, out_fig);
    close(fig);
    fprintf('Saved: %s\n', out_png);
end
end

function y = wrap_to_180_local(x)
y = mod(x + 180, 360) - 180;
end
