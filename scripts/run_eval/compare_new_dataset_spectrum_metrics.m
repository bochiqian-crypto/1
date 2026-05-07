function compare_new_dataset_spectrum_metrics()
% compare_new_dataset_spectrum_metrics
% Spatial-spectrum quality comparison on:
% D:\shuju\组会汇报\资料
%
% Metrics:
% - Peak-to-sidelobe ratio (PSLR, dB)
% - Mainlobe width (-3 dB) on theta/phi cuts
% - Pseudo-peak count (outside mainlobe, above -6 dB)
% - Peak localization offset to given truth (theta=106, phi=73)

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));

data_dir = fullfile('D:\', 'shuju', '组会汇报', '资料');
if exist(data_dir, 'dir') ~= 7
    error('Data directory not found: %s', data_dir);
end

truth_theta_deg = 106;
truth_phi_deg = 73;
apply_reverb = true;
reverb_rt60_s = 0.18;    % light reverberation
reverb_mix = 0.25;       % dry/wet mix

audio_files = { ...
    'soundarraych0-31-3m.wav', ...
    'soundarraych32-63-3m.wav', ...
    'soundarraych64-95-3m.wav', ...
    'soundarraych96-127-3m.wav'};

audio_all = [];
fs = [];
for i = 1:numel(audio_files)
    p = fullfile(data_dir, audio_files{i});
    [x, fs_i] = audioread(p);
    if isempty(fs), fs = fs_i; end
    if fs_i ~= fs
        error('Sample rate mismatch on %s', p);
    end
    audio_all = [audio_all, x]; %#ok<AGROW>
end

S = load(fullfile(data_dir, 'p_mic_new.mat'));
fn = fieldnames(S);
p_mic = S.(fn{1});
mic_xyz = [p_mic(1,:).'/1000, p_mic(2,:).'/1000, zeros(size(p_mic,2),1)];

M = min(size(audio_all,2), size(mic_xyz,1));
audio_all = audio_all(:, 1:M);
mic_xyz = mic_xyz(1:M, :);

if apply_reverb
    audio_all = add_light_reverb_local(audio_all, fs, reverb_rt60_s, reverb_mix);
end

% Reduce channels for speed while keeping aperture.
use_mics = 1:4:M;
audio_all = audio_all(:, use_mics);
mic_xyz = mic_xyz(use_mics, :);
M = size(audio_all, 2);

% Snapshot FFT settings.
Nfft = 1024;
frame_len = 1024;
n_snap = 96;
N = size(audio_all, 1);
start_idx = round(linspace(1, N - frame_len + 1, n_snap));

% Frequency selection (same band style as provided scripts).
f_all = (0:Nfft-1).' * (fs / Nfft);
fmask = (f_all >= 20000) & (f_all <= 35000);
fsel = find(fmask);
if numel(fsel) > 28
    pick = round(linspace(1, numel(fsel), 28));
    fsel = fsel(pick);
end
f_use = f_all(fsel);
F = numel(f_use);

% Build X(f, t, m).
X = zeros(F, n_snap, M);
for t = 1:n_snap
    seg = audio_all(start_idx(t):(start_idx(t)+frame_len-1), :);
    Xfft = fft(seg, Nfft, 1);
    X(:, t, :) = Xfft(fsel, :);
end

theta_deg = 30:1:120;
phi_deg = 30:1:120;

pairs = nchoosek(1:M, 2);
P = size(pairs, 1);

% Pair weights for MCC.
pair_w_mcc = compute_mcc_pair_weights_local(X, pairs);
pair_w_uni = ones(P,1);

algos = { ...
    struct('name', 'SRP-PHAT', 'kind', 'srp',   'beta', 1.0, 'pair_w', pair_w_uni), ...
    struct('name', 'MCC-SRP',  'kind', 'srp',   'beta', 0.7, 'pair_w', pair_w_mcc), ...
    struct('name', 'SS-MUSIC', 'kind', 'music', 'beta', 1.0, 'pair_w', pair_w_uni) ...
    };

if apply_reverb
    out_dir = fullfile(root_dir, 'results', 'new_dataset_compare', 'spectrum_quality_reverb');
else
    out_dir = fullfile(root_dir, 'results', 'new_dataset_compare', 'spectrum_quality');
end
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

rows = {};
for ai = 1:numel(algos)
    A = algos{ai};
    fprintf('Computing spectrum for %s...\n', A.name);
    if strcmp(A.kind, 'srp')
        Pmap = compute_srp_spec_local(X, f_use, mic_xyz, theta_deg, phi_deg, pairs, A.pair_w, A.beta);
    else
        Pmap = compute_music_spec_local(X, f_use, mic_xyz, theta_deg, phi_deg);
    end
    Pmap = force_map_size_local(Pmap, numel(theta_deg), numel(phi_deg));

    met = evaluate_spectrum_quality_local(Pmap, theta_deg, phi_deg, truth_theta_deg, truth_phi_deg);

    rows(ai, :) = { ...
        string(A.name), ...
        met.peak_theta_deg, ...
        met.peak_phi_deg, ...
        met.peak_offset_deg, ...
        met.pslr_db, ...
        met.mainlobe_theta_bw_deg, ...
        met.mainlobe_phi_bw_deg, ...
        met.pseudo_peak_count};

    fig = figure('Visible', 'off', 'Position', [80, 80, 1600, 520]);
    tiledlayout(1,3, 'Padding', 'compact', 'TileSpacing', 'compact');

    % 2D spectrum map.
    nexttile;
    PdB = 10*log10(Pmap / max(Pmap(:) + eps));
    imagesc(phi_deg, theta_deg, PdB);
    axis xy;
    colormap turbo;
    colorbar;
    caxis([-20, 0]);
    hold on;
    plot(truth_phi_deg, truth_theta_deg, 'wx', 'MarkerSize', 10, 'LineWidth', 2);
    plot(met.peak_phi_deg, met.peak_theta_deg, 'wo', 'MarkerSize', 8, 'LineWidth', 1.5);
    hold off;
    xlabel('\phi (deg)');
    ylabel('\theta (deg)');
    title(sprintf('%s Spatial Spectrum (dB)', A.name));

    % Theta cut at peak phi.
    nexttile;
    [~, ip] = min(abs(phi_deg - met.peak_phi_deg));
    cut_th = Pmap(:, ip);
    cut_th_db = 10*log10(cut_th / max(cut_th));
    plot(theta_deg, cut_th_db, 'b-', 'LineWidth', 1.4); hold on;
    yline(-3, '--', 'Color', [0.3 0.3 0.3]);
    xline(met.peak_theta_deg, '--', 'Color', [0.8 0.2 0.2]);
    grid on;
    xlabel('\theta (deg)');
    ylabel('Rel. Power (dB)');
    title(sprintf('\\theta cut @ \\phi=%.1f, BW_{-3dB}=%.1f^o', met.peak_phi_deg, met.mainlobe_theta_bw_deg));

    % Phi cut at peak theta.
    nexttile;
    [~, it] = min(abs(theta_deg - met.peak_theta_deg));
    cut_ph = Pmap(it, :);
    cut_ph_db = 10*log10(cut_ph / max(cut_ph));
    plot(phi_deg, cut_ph_db, 'm-', 'LineWidth', 1.4); hold on;
    yline(-3, '--', 'Color', [0.3 0.3 0.3]);
    xline(met.peak_phi_deg, '--', 'Color', [0.8 0.2 0.2]);
    grid on;
    xlabel('\phi (deg)');
    ylabel('Rel. Power (dB)');
    title(sprintf('\\phi cut @ \\theta=%.1f, BW_{-3dB}=%.1f^o', met.peak_theta_deg, met.mainlobe_phi_bw_deg));

    sgtitle(sprintf('%s | PSLR=%.2f dB | PseudoPeaks=%d | PeakOffset=%.2f^o', ...
        A.name, met.pslr_db, met.pseudo_peak_count, met.peak_offset_deg));

    saveas(fig, fullfile(out_dir, sprintf('spectrum_%s.png', sanitize_name_local(A.name))));
    saveas(fig, fullfile(out_dir, sprintf('spectrum_%s.fig', sanitize_name_local(A.name))));
    close(fig);

    % 3D spectrum surface: z-axis is dB relative to peak.
    f3 = figure('Visible', 'off', 'Position', [120, 80, 1100, 760]);
    [PHI, THETA] = meshgrid(phi_deg, theta_deg);
    surf(PHI, THETA, PdB, 'EdgeColor', 'none');
    colormap turbo;
    colorbar;
    caxis([-20, 0]);
    zlim([-20, 0]);
    hold on;
    plot3(truth_phi_deg, truth_theta_deg, interp2(PHI, THETA, PdB, truth_phi_deg, truth_theta_deg, 'linear', -20), ...
        'wx', 'MarkerSize', 12, 'LineWidth', 2);
    plot3(met.peak_phi_deg, met.peak_theta_deg, 0, ...
        'wo', 'MarkerSize', 10, 'LineWidth', 1.8);
    hold off;
    xlabel('\phi (deg)');
    ylabel('\theta (deg)');
    zlabel('Spectrum Peak (dB, max=0 dB)');
    title(sprintf('%s 3D Spatial Spectrum', A.name));
    view(45, 35);
    grid on;
    saveas(f3, fullfile(out_dir, sprintf('spectrum3d_%s.png', sanitize_name_local(A.name))));
    saveas(f3, fullfile(out_dir, sprintf('spectrum3d_%s.fig', sanitize_name_local(A.name))));
    close(f3);
end

T = cell2table(rows, 'VariableNames', ...
    {'method','peak_theta_deg','peak_phi_deg','peak_offset_deg', ...
     'pslr_db','mainlobe_theta_bw_deg','mainlobe_phi_bw_deg','pseudo_peak_count'});
writetable(T, fullfile(out_dir, 'spectrum_quality_summary.csv'));
disp(T);

% Summary bar chart.
fb = figure('Visible', 'off', 'Position', [100, 100, 1200, 700]);
tiledlayout(2,2, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
bar(categorical(T.method), T.pslr_db);
title('PSLR (dB, higher better)'); grid on;

nexttile;
bar(categorical(T.method), T.mainlobe_theta_bw_deg);
title('Mainlobe Width \theta (-3 dB, lower better)'); grid on;

nexttile;
bar(categorical(T.method), T.mainlobe_phi_bw_deg);
title('Mainlobe Width \phi (-3 dB, lower better)'); grid on;

nexttile;
bar(categorical(T.method), T.pseudo_peak_count);
title('Pseudo Peak Count (lower better)'); grid on;

saveas(fb, fullfile(out_dir, 'spectrum_quality_bars.png'));
close(fb);

fprintf('Saved summary table: %s\n', fullfile(out_dir, 'spectrum_quality_summary.csv'));
fprintf('Saved figures dir: %s\n', out_dir);
end

function y = add_light_reverb_local(x, fs, rt60, wet_mix)
% Lightweight synthetic room response: direct + early reflections + late tail.
if wet_mix <= 0
    y = x;
    return;
end
wet_mix = min(max(wet_mix, 0), 1);
rt60 = max(rt60, 0.05);

Lrir = max(64, round(rt60 * fs));
t = (0:Lrir-1).' / fs;
env = exp(-6.9078 * t / rt60); % -60 dB at RT60

% Late tail (colored-noise-like simple model).
rng(42);
tail = randn(Lrir, 1) .* env;

% Early reflections.
rir = zeros(Lrir, 1);
rir(1) = 1.0;
early_ms = [5, 11, 17, 29];
early_g = [0.45, 0.34, 0.25, 0.18];
for i = 1:numel(early_ms)
    d = max(1, round(early_ms(i) * 1e-3 * fs));
    if d <= Lrir
        rir(d) = rir(d) + early_g(i);
    end
end
rir = rir + 0.06 * tail;
rir = rir / max(abs(rir), 1e-12);

% Apply same room response to all channels for fair algorithm comparison.
y_wet = zeros(size(x));
for ch = 1:size(x, 2)
    xch = reshape(x(:, ch), [], 1);
    h = reshape(rir, [], 1);
    y_wet(:, ch) = filter(h, 1, xch);
end

y = (1 - wet_mix) * x + wet_mix * y_wet;
mx = max(abs(y(:)));
if mx > 1
    y = y / mx;
end
end

function Pmap = compute_srp_spec_local(X, f_use, mic_xyz, theta_deg, phi_deg, pairs, pair_w, beta)
nTheta = numel(theta_deg);
nPhi = numel(phi_deg);
Pmap = zeros(nTheta, nPhi);
th_rad = deg2rad(theta_deg);
ph_rad = deg2rad(phi_deg);

F = numel(f_use);
P = size(pairs,1);
G = zeros(F, P);
for fi = 1:F
    for p = 1:P
        i = pairs(p,1); j = pairs(p,2);
        Xi = squeeze(X(fi,:,i)).';
        Xj = squeeze(X(fi,:,j)).';
        Cij = Xi .* conj(Xj);
        g = Cij ./ max(abs(Cij).^beta, 1e-12);
        G(fi,p) = mean(g);
    end
end

c = 343;
for it = 1:nTheta
    for ip = 1:nPhi
        th = th_rad(it);
        ph = ph_rad(ip);
        uv = [sin(th)*cos(ph); cos(th); sin(th)*sin(ph)];
        s = 0;
        for fi = 1:F
            ff = f_use(fi);
            for p = 1:P
                i = pairs(p,1); j = pairs(p,2);
                dt = -((mic_xyz(i,:)-mic_xyz(j,:)) * uv) / c;
                phase = exp(-1j * 2*pi*ff*dt);
                s = s + pair_w(p) * real(G(fi,p) * phase);
            end
        end
        Pmap(it,ip) = s / (F * P);
    end
end
Pmap = Pmap - min(Pmap(:));
den = max(Pmap(:));
den = max(den, 1e-12);
Pmap = Pmap ./ den;
end

function Pmap = compute_music_spec_local(X, f_use, mic_xyz, theta_deg, phi_deg)
[~, ~, M] = size(X);
nTheta = numel(theta_deg);
nPhi = numel(phi_deg);
Pmap = zeros(nTheta, nPhi);
th_rad = deg2rad(theta_deg);
ph_rad = deg2rad(phi_deg);

c = 343;
for fi = 1:numel(f_use)
    ff = f_use(fi);
    Xf = squeeze(X(fi,:,:)); % T x M
    R = (Xf' * conj(Xf)) / max(size(Xf,1), 1);
    R = (R + R') / 2;
    [V,D] = eig(R);
    [~,ord] = sort(real(diag(D)), 'descend');
    V = V(:,ord);
    En = V(:, 2:end); % one-source MUSIC
    for it = 1:nTheta
        for ip = 1:nPhi
            th = th_rad(it);
            ph = ph_rad(ip);
            uv = [sin(th)*cos(ph); cos(th); sin(th)*sin(ph)];
            a = exp(-1j * 2*pi*ff/ c * (mic_xyz * uv));
            den = real(a' * (En*En') * a);
            Pmap(it,ip) = Pmap(it,ip) + 1 / max(den, 1e-9);
        end
    end
end
Pmap = Pmap - min(Pmap(:));
den = max(Pmap(:));
den = max(den, 1e-12);
Pmap = Pmap ./ den;
end

function w = compute_mcc_pair_weights_local(X, pairs)
[F, ~, M] = size(X);
R = zeros(M, M);
for fi = 1:F
    Xf = squeeze(X(fi,:,:)); % T x M
    for t = 1:size(Xf,1)
        xx = Xf(t,:).';
        xx = xx ./ max(abs(xx), 1e-12);
        R = R + (xx * xx');
    end
end
R = R / max(F * size(X,2), 1);
[V,D] = eig((R + R')/2);
[~,id] = max(real(diag(D)));
u = abs(V(:,id));
u = u / max(mean(u), 1e-12);

w = zeros(size(pairs,1),1);
for p = 1:size(pairs,1)
    i = pairs(p,1); j = pairs(p,2);
    w(p) = sqrt(u(i) * u(j));
end
w = w / max(mean(w), 1e-12);
end

function met = evaluate_spectrum_quality_local(P, theta_deg, phi_deg, truth_theta, truth_phi)
[nTheta, nPhi] = size(P);
[~, idx] = max(P(:));
[it_peak, ip_peak] = ind2sub(size(P), idx);
peak_theta = theta_deg(it_peak);
peak_phi = phi_deg(ip_peak);

% Use global peak as mainlobe center.
main = P(it_peak, ip_peak);
main_excl_r = 6; % deg

TH = repmat(theta_deg(:), 1, nPhi);
PH = repmat(phi_deg(:).', nTheta, 1);
d = sqrt((TH - peak_theta).^2 + (PH - peak_phi).^2);
mask_side = d > main_excl_r;
side_max = max(P(mask_side));
pslr = 10*log10(max(main,1e-12) / max(side_max,1e-12));

% Pseudo peaks: local maxima above -6 dB outside mainlobe.
pk = local_max_mask_local(P);
pk = pk & (10*log10(P / max(main,1e-12)) >= -6) & mask_side;
pseudo_count = sum(pk(:));

% -3 dB mainlobe width on cuts.
th_cut = P(:, ip_peak);
ph_cut = P(it_peak, :).';
th_bw = width_3db_local(th_cut, theta_deg, it_peak);
ph_bw = width_3db_local(ph_cut, phi_deg, ip_peak);

peak_off = sqrt((peak_theta - truth_theta)^2 + (peak_phi - truth_phi)^2);

met = struct();
met.peak_theta_deg = peak_theta;
met.peak_phi_deg = peak_phi;
met.peak_offset_deg = peak_off;
met.pslr_db = pslr;
met.mainlobe_theta_bw_deg = th_bw;
met.mainlobe_phi_bw_deg = ph_bw;
met.pseudo_peak_count = pseudo_count;
end

function bw = width_3db_local(cut, axis_deg, idx0)
cut = cut(:);
if idx0 < 1 || idx0 > numel(cut) || ~isfinite(cut(idx0))
    bw = NaN; return;
end
thr = cut(idx0) * 0.5;
L = idx0;
while L > 1 && cut(L-1) >= thr
    L = L - 1;
end
R = idx0;
while R < numel(cut) && cut(R+1) >= thr
    R = R + 1;
end
bw = axis_deg(R) - axis_deg(L);
end

function m = local_max_mask_local(A)
[n1,n2] = size(A);
m = false(n1,n2);
for i = 2:n1-1
    for j = 2:n2-1
        v = A(i,j);
        nb = A(i-1:i+1, j-1:j+1);
        nb(2,2) = -inf;
        if all(v >= nb(:))
            m(i,j) = true;
        end
    end
end
end

function s = sanitize_name_local(x)
s = lower(char(x));
s = strrep(s, ' ', '_');
s = strrep(s, '+', 'plus');
s = strrep(s, '-', '_');
end

function P = force_map_size_local(P, nTheta, nPhi)
if isequal(size(P), [nTheta, nPhi])
    return;
end
if numel(P) == nTheta * nPhi
    P = reshape(P, nTheta, nPhi);
    return;
end
error('Unexpected spectrum size: got [%d %d], expected [%d %d] or %d elements.', ...
    size(P,1), size(P,2), nTheta, nPhi, nTheta*nPhi);
end
