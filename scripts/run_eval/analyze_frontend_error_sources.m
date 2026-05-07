function analyze_frontend_error_sources(raw_tag)
% analyze_frontend_error_sources
% Diagnose which frontend DOA behaviors dominate azimuth error.
%
% Usage:
%   analyze_frontend_error_sources
%   analyze_frontend_error_sources('raw_srp_beta07')

if nargin < 1 || isempty(raw_tag)
    raw_tag = 'raw_srp';
end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));

index_file = fullfile(root_dir, 'data', 'index', 'sequence_index.csv');
Tidx = load_sequence_index(index_file);
Tidx = Tidx(contains(lower(Tidx.sequence_id), '_dicit'), :);

out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
out_summary = fullfile(out_dir, [raw_tag '_frontend_error_sources_summary.csv']);
out_bins = fullfile(out_dir, [raw_tag '_frontend_error_sources_bins.csv']);

rows_sum = cell(height(Tidx), 17);
rows_bin = {};
bin_row = 0;

for i = 1:height(Tidx)
    seq_id = char(Tidx.sequence_id(i));
    seq = load_sequence(char(Tidx.prepared_file(i)));
    pred_file = fullfile(root_dir, 'results', 'predictions', raw_tag, [seq_id '_' raw_tag '.mat']);
    if exist(pred_file, 'file') ~= 2
        warning('Missing prediction file: %s', pred_file);
        continue;
    end

    S = load(pred_file, 'result');
    pred = S.result.pred.azimuth(:);
    gt = seq.gt.azimuth(:);
    if isfield(S.result.pred, 'score')
        score = S.result.pred.score(:);
    else
        score = nan(size(pred));
    end

    m = isfinite(pred) & isfinite(gt);
    pred = pred(m);
    gt = gt(m);
    score = score(m);
    n = numel(pred);
    if n < 10
        warning('Too few valid frames for %s', seq_id);
        continue;
    end

    e = wrap_to_pi_local(pred - gt);
    abs_e_deg = rad2deg(abs(e));
    mae = mean(abs_e_deg, 'omitnan');
    rmse = sqrt(mean(abs_e_deg .^ 2, 'omitnan'));
    p95 = prctile(abs_e_deg, 95);
    outlier_rate = mean(abs_e_deg > 30, 'omitnan');

    % Global-bias diagnostics
    mu_err_deg = rad2deg(angle(mean(exp(1i * e))));

    % Ambiguity diagnostics: which transform best explains each frame
    cands = [pred, -pred, wrap_to_pi_local(pred + pi), wrap_to_pi_local(-pred + pi)];
    cand_name = ["az","neg_az","az_plus_pi","neg_az_plus_pi"];
    best_idx = zeros(n, 1);
    for k = 1:n
        ek = abs(wrap_to_pi_local(cands(k, :) - gt(k)));
        [~, id] = min(ek);
        best_idx(k) = id;
    end
    frac_neg = mean(best_idx == 2);
    frac_pipi = mean(best_idx == 3 | best_idx == 4);
    frac_identity = mean(best_idx == 1);

    % Score-error relation
    if all(~isfinite(score))
        corr_score = NaN;
        q_edges = [0 0 0 0];
    else
        corr_score = corr(score, abs_e_deg, 'Rows', 'complete', 'Type', 'Spearman');
        q_edges = quantile(score, [0 1/3 2/3 1]);
        q_edges = unique(q_edges);
        if numel(q_edges) < 4
            q_edges = linspace(min(score), max(score) + eps, 4);
        end
    end

    % Bin-level stats
    if any(isfinite(score))
        for b = 1:3
            lo = q_edges(b);
            hi = q_edges(b+1);
            if b < 3
                mb = score >= lo & score < hi;
            else
                mb = score >= lo & score <= hi;
            end
            if ~any(mb)
                continue;
            end
            bin_row = bin_row + 1;
            rows_bin{bin_row,1} = string(seq_id); %#ok<AGROW>
            rows_bin{bin_row,2} = b; %#ok<AGROW>
            rows_bin{bin_row,3} = lo; %#ok<AGROW>
            rows_bin{bin_row,4} = hi; %#ok<AGROW>
            rows_bin{bin_row,5} = sum(mb); %#ok<AGROW>
            rows_bin{bin_row,6} = mean(abs_e_deg(mb), 'omitnan'); %#ok<AGROW>
            rows_bin{bin_row,7} = sqrt(mean(abs_e_deg(mb).^2, 'omitnan')); %#ok<AGROW>
            rows_bin{bin_row,8} = mean(abs_e_deg(mb) > 30, 'omitnan'); %#ok<AGROW>
        end
    end

    rows_sum{i,1} = string(seq_id);
    rows_sum{i,2} = n;
    rows_sum{i,3} = mae;
    rows_sum{i,4} = rmse;
    rows_sum{i,5} = p95;
    rows_sum{i,6} = outlier_rate;
    rows_sum{i,7} = mu_err_deg;
    rows_sum{i,8} = frac_identity;
    rows_sum{i,9} = frac_neg;
    rows_sum{i,10} = frac_pipi;
    rows_sum{i,11} = corr_score;
    rows_sum{i,12} = classify_issue_local(mae, outlier_rate, frac_neg, frac_pipi, corr_score, mu_err_deg);
    rows_sum{i,13} = action_local(rows_sum{i,12});
    rows_sum{i,14} = raw_tag;
    rows_sum{i,15} = mean(score, 'omitnan');
    rows_sum{i,16} = std(score, 'omitnan');
    rows_sum{i,17} = datestr(now, 'yyyy-mm-dd HH:MM:SS');
end

Ts = cell2table(rows_sum, 'VariableNames', ...
    {'sequence_id','n_valid','mae_deg','rmse_deg','p95_deg','outlier_rate_gt30', ...
     'mean_signed_err_deg','frac_identity_best','frac_neg_best','frac_pi_flip_best', ...
     'spearman_score_vs_abs_err','dominant_issue','suggested_action','raw_tag', ...
     'score_mean','score_std','timestamp'});
Ts = Ts(~cellfun(@isempty, Ts.sequence_id), :);
writetable(Ts, out_summary);

if ~isempty(rows_bin)
    Tb = cell2table(rows_bin, 'VariableNames', ...
        {'sequence_id','score_bin','score_lo','score_hi','n_frames','mae_deg','rmse_deg','outlier_rate_gt30'});
    writetable(Tb, out_bins);
else
    Tb = table();
end

disp(Ts(:, {'sequence_id','mae_deg','outlier_rate_gt30','frac_neg_best','frac_pi_flip_best','spearman_score_vs_abs_err','dominant_issue','suggested_action'}));
if ~isempty(Tb)
    disp(Tb);
end
fprintf('Saved summary: %s\n', out_summary);
fprintf('Saved bins: %s\n', out_bins);
end

function issue = classify_issue_local(mae, outlier_rate, frac_neg, frac_pipi, corr_score, mu_err_deg)
if frac_neg > 0.35
    issue = "Sign convention / orientation mismatch";
elseif frac_pipi > 0.25
    issue = "Front-back ambiguity / pi flips";
elseif isfinite(corr_score) && corr_score < -0.15
    issue = "Score calibration mismatch";
elseif abs(mu_err_deg) > 8
    issue = "Systematic bias offset";
elseif outlier_rate > 0.20
    issue = "Burst outliers under reverberation/noise";
elseif mae > 18
    issue = "Low-SNR / weak peak discrimination";
else
    issue = "No single dominant frontend failure";
end
end

function act = action_local(issue)
switch string(issue)
    case "Sign convention / orientation mismatch"
        act = "Re-check azimuth frame mapping and array rotation usage";
    case "Front-back ambiguity / pi flips"
        act = "Add temporal continuity and candidate disambiguation";
    case "Score calibration mismatch"
        act = "Rebuild confidence score from peak sharpness + innovation";
    case "Systematic bias offset"
        act = "Estimate per-recording bias and compensate";
    case "Burst outliers under reverberation/noise"
        act = "Strengthen robust gating and sub-band reliability weighting";
    case "Low-SNR / weak peak discrimination"
        act = "Tune band selection and PHAT-beta, add denoising";
    otherwise
        act = "Proceed with targeted ablation";
end
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2 * pi) - pi;
end
