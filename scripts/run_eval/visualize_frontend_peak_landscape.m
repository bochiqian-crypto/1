function visualize_frontend_peak_landscape()
% visualize_frontend_peak_landscape
% Visualize SRP spectrum peak multiplicity for LOCATA task3/dicit recordings.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
repo_root = fileparts(root_dir);
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));
addpath(fullfile(root_dir, 'configs', 'frontend'));
addpath(repo_root);

data_cfg = locata_main();
cfg = srp_default();
cfg.phat_beta = 0.7;
cfg.frame_stride = 1;

index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics', 'peak_visuals');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

summary_rows = cell(height(T), 8);
frame_rows = {};
fr = 0;

for i = 1:height(T)
    seq = load_sequence(char(T.prepared_file(i)));
    seq_id = char(T.sequence_id(i));
    fprintf('Analyzing peaks on %s\n', seq_id);

    vad = load_vad_source_local(seq);
    step_idx = 1:max(1, cfg.frame_stride):numel(seq.timestamps);
    peak_counts = nan(numel(step_idx), 1);
    valid_k = nan(numel(step_idx), 1);

    rep_spec = [];
    rep_peaks = [];
    rep_az = [];
    rep_el = [];
    rep_count = -inf;
    rep_ts = NaN;

    for kk = 1:numel(step_idx)
        k = step_idx(kk);
        if ~isempty(vad)
            sample_idx = round(seq.timestamps_audio(k) * seq.fs) + 1;
            sample_idx = max(1, min(numel(vad), sample_idx));
            if vad(sample_idx) <= 0
                continue;
            end
        end

        frame = get_frame_slice(seq, k, cfg);
        mic_xyz = squeeze(seq.mic_xyz_all(k, :, :));
        [spec, az_deg, el_deg] = compute_srp_spec_local(frame.audio, seq.fs, mic_xyz, cfg);
        [pk_ia, pk_ie] = detect_local_peaks_local(spec);

        n_pk = numel(pk_ia);
        peak_counts(kk) = n_pk;
        valid_k(kk) = k;

        fr = fr + 1;
        frame_rows{fr, 1} = string(seq_id); %#ok<AGROW>
        frame_rows{fr, 2} = k; %#ok<AGROW>
        frame_rows{fr, 3} = seq.timestamps(k); %#ok<AGROW>
        frame_rows{fr, 4} = n_pk; %#ok<AGROW>

        if n_pk > rep_count
            rep_count = n_pk;
            rep_spec = spec;
            rep_peaks = [pk_ia(:), pk_ie(:)];
            rep_az = az_deg;
            rep_el = el_deg;
            rep_ts = seq.timestamps(k);
        end
    end

    m = isfinite(peak_counts);
    counts = peak_counts(m);
    if isempty(counts)
        warning('No valid voiced frames for %s', seq_id);
        continue;
    end

    f = figure('Visible', 'off', 'Position', [80, 80, 1400, 520]);
    tiledlayout(1,2, 'Padding', 'compact', 'TileSpacing', 'compact');

    nexttile;
    imagesc(rep_az, rep_el, rep_spec.');
    axis xy;
    xlabel('Azimuth (deg)');
    ylabel('Elevation (deg)');
    title(sprintf('%s Representative Frame (t=%.2fs, peaks=%d)', seq_id, rep_ts, rep_count), 'Interpreter', 'none');
    colorbar;
    hold on;
    if ~isempty(rep_peaks)
        scatter(rep_az(rep_peaks(:,1)), rep_el(rep_peaks(:,2)), 30, 'w', 'filled', 'MarkerFaceAlpha', 0.9);
    end
    hold off;

    nexttile;
    histogram(counts, 'BinMethod', 'integers');
    xlabel('Detected Peaks per Voiced Frame');
    ylabel('Frame Count');
    title(sprintf('%s Peak Count Distribution', seq_id), 'Interpreter', 'none');
    grid on;

    out_png = fullfile(out_dir, [seq_id '_peak_landscape.png']);
    saveas(f, out_png);
    close(f);

    summary_rows{i,1} = string(seq_id);
    summary_rows{i,2} = numel(counts);
    summary_rows{i,3} = mean(counts, 'omitnan');
    summary_rows{i,4} = median(counts, 'omitnan');
    summary_rows{i,5} = prctile(counts, 95);
    summary_rows{i,6} = max(counts);
    summary_rows{i,7} = rep_count;
    summary_rows{i,8} = out_png;
end

Ts = cell2table(summary_rows, 'VariableNames', ...
    {'sequence_id','n_voiced_frames','mean_peaks','median_peaks','p95_peaks','max_peaks','rep_frame_peaks','figure_file'});
Ts = Ts(~cellfun(@isempty, Ts.sequence_id), :);
writetable(Ts, fullfile(out_dir, 'peak_count_summary.csv'));

if ~isempty(frame_rows)
    Tf = cell2table(frame_rows, 'VariableNames', {'sequence_id','frame_idx','timestamp_s','n_peaks'});
    writetable(Tf, fullfile(out_dir, 'peak_count_per_frame.csv'));
end

disp(Ts);
fprintf('Saved peak visuals to: %s\n', out_dir);
end

function [spec, az_deg, el_deg] = compute_srp_spec_local(seg, fs, mic_pos, cfg)
c = cfg.c;
use_mics = cfg.use_mics(:).';
use_mics = use_mics(use_mics >= 1 & use_mics <= size(seg, 2));
if isempty(use_mics)
    use_mics = 1:size(seg, 2);
end
seg = seg(:, use_mics);
r = mic_pos(use_mics, :).';
M = size(seg, 2);
N = size(seg, 1);

Nfft = 2 ^ nextpow2(N);
X = fft(seg, Nfft, 1);
f = (0:Nfft-1).' * (fs / Nfft);
fmask = (f >= cfg.freq_low) & (f <= cfg.freq_high);
fmask(1) = false;

max_d = 0;
for i = 1:M
    for j = i+1:M
        max_d = max(max_d, norm(r(:, i) - r(:, j)));
    end
end
maxlag = ceil((max_d / c) * fs) + 2;
Ng = 2 * maxlag + 1;

pairs = build_pairs_local(M, cfg.pair_mode);
P = size(pairs, 1);
gcc = zeros(Ng, P);
for p = 1:P
    i = pairs(p, 1);
    j = pairs(p, 2);
    Gij = X(:, i) .* conj(X(:, j));
    beta = cfg.phat_beta;
    Gij = Gij ./ max(abs(Gij) .^ beta, 1e-12);
    Gij(~fmask) = 0;
    cc = real(ifft(Gij, Nfft));
    cc = [cc(end-maxlag+1:end); cc(1:maxlag+1)];
    gcc(:, p) = cc;
end

az_deg = cfg.az_grid_deg(:).';
el_deg = cfg.el_grid_deg(:).';
az_grid = deg2rad(az_deg);
el_grid = deg2rad(el_deg);
spec = zeros(numel(az_grid), numel(el_grid));
for ie = 1:numel(el_grid)
    el = el_grid(ie);
    ce = cos(el);
    se = sin(el);
    for ia = 1:numel(az_grid)
        az = az_grid(ia);
        u = [ce * cos(az); ce * sin(az); se];
        s = 0;
        for p = 1:P
            i = pairs(p, 1);
            j = pairs(p, 2);
            dt = -((r(:, i) - r(:, j)).' * u) / c;
            lag = round(dt * fs);
            if lag < -maxlag || lag > maxlag
                continue;
            end
            idx = lag + maxlag + 1;
            s = s + gcc(idx, p);
        end
        spec(ia, ie) = s;
    end
end
end

function pairs = build_pairs_local(M, pair_mode)
pairs = zeros(0, 2);
mode = lower(string(pair_mode));
if mode == "allpairs"
    for i = 1:M
        for j = i+1:M
            pairs(end+1, :) = [i, j]; %#ok<AGROW>
        end
    end
else
    for j = 2:M
        pairs(end+1, :) = [1, j]; %#ok<AGROW>
    end
end
end

function [pk_ia, pk_ie] = detect_local_peaks_local(spec)
v = spec;
v = v - min(v(:));
if max(v(:)) <= 0
    pk_ia = [];
    pk_ie = [];
    return;
end
vn = v / max(v(:));
thr = 0.55;
[Na, Ne] = size(vn);
pk = false(Na, Ne);

for ie = 1:Ne
    for ia = 1:Na
        if vn(ia, ie) < thr
            continue;
        end
        is_pk = true;
        for de = -1:1
            je = ie + de;
            if je < 1 || je > Ne
                continue;
            end
            for da = -1:1
                if da == 0 && de == 0
                    continue;
                end
                ja = ia + da;
                if ja < 1
                    ja = Na;
                elseif ja > Na
                    ja = 1;
                end
                if vn(ja, je) > vn(ia, ie)
                    is_pk = false;
                    break;
                end
            end
            if ~is_pk
                break;
            end
        end
        pk(ia, ie) = is_pk;
    end
end

[pk_ia, pk_ie] = find(pk);
end

function vad = load_vad_source_local(seq)
vad = [];
if ~isfield(seq, 'meta') || ~isfield(seq.meta, 'array_path') || ~isfield(seq.meta, 'source_name')
    return;
end
vad_file = fullfile(seq.meta.array_path, ['VAD_source_' seq.meta.source_name '.txt']);
if exist(vad_file, 'file') ~= 2
    return;
end
opts = delimitedTextImportOptions('DataLines', [2, Inf], 'Delimiter', {',',';','\t',' '});
opts.ConsecutiveDelimitersRule = 'join';
opts.ExtraColumnsRule = 'ignore';
opts.EmptyLineRule = 'read';
opts.VariableNames = {'vad'};
opts.VariableTypes = {'double'};
T = readtable(vad_file, opts);
vad = T.vad;
end
