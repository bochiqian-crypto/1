function diagnose_frontend_vs_backend()
% diagnose_frontend_vs_backend
% Diagnose whether bottleneck is mainly frontend DOA or backend tracking.
%
% Inputs:
%   Reads:
%     results/metrics/raw_srp/raw_srp_metrics.csv
%     results/metrics/kf/kf_metrics.csv
%     results/metrics/adaptive_v1/adaptive_v1_metrics.csv (optional)
%
% Outputs:
%   Writes:
%     results/metrics/diagnostics/frontend_backend_diagnosis.csv

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));

raw_file = fullfile(root_dir, 'results', 'metrics', 'raw_srp', 'raw_srp_metrics.csv');
kf_file = fullfile(root_dir, 'results', 'metrics', 'kf', 'kf_metrics.csv');
adp_file = fullfile(root_dir, 'results', 'metrics', 'adaptive_v1', 'adaptive_v1_metrics.csv');
out_dir = fullfile(root_dir, 'results', 'metrics', 'diagnostics');
out_file = fullfile(out_dir, 'frontend_backend_diagnosis.csv');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

if exist(raw_file, 'file') ~= 2 || exist(kf_file, 'file') ~= 2
    error('Missing required metric files: raw_srp or kf.');
end

Tr = readtable(raw_file);
Tk = readtable(kf_file);
has_adp = exist(adp_file, 'file') == 2;
if has_adp
    Ta = readtable(adp_file);
else
    Ta = table();
end

seq_ids = string(Tr.sequence_id);
n = numel(seq_ids);

rows = cell(n, 15);
for i = 1:n
    seq = seq_ids(i);
    idxr = find(string(Tr.sequence_id) == seq, 1, 'first');
    idxk = find(string(Tk.sequence_id) == seq, 1, 'first');
    if isempty(idxr) || isempty(idxk)
        continue;
    end

    raw_mae = Tr.mae_deg(idxr);
    raw_rmse = Tr.rmse_deg(idxr);
    kf_mae = Tk.mae_deg(idxk);
    kf_rmse = Tk.rmse_deg(idxk);

    if has_adp
        idxa = find(string(Ta.sequence_id) == seq, 1, 'first');
        if isempty(idxa)
            adp_mae = NaN;
            adp_rmse = NaN;
        else
            adp_mae = Ta.mae_deg(idxa);
            adp_rmse = Ta.rmse_deg(idxa);
        end
    else
        adp_mae = NaN;
        adp_rmse = NaN;
    end

    backend_gain_mae = raw_mae - kf_mae;
    backend_gain_rmse = raw_rmse - kf_rmse;
    backend_gain_ratio = backend_gain_mae / max(raw_mae, eps);

    adapt_gain_mae = kf_mae - adp_mae;
    adapt_gain_rmse = kf_rmse - adp_rmse;
    adapt_gain_ratio = adapt_gain_mae / max(kf_mae, eps);

    if raw_mae >= 15 && backend_gain_ratio < 0.1
        diagnosis = "Frontend bottleneck";
        next_action = "Improve DOA frontend";
    elseif raw_mae < 15 && backend_gain_ratio < 0.05
        diagnosis = "Backend bottleneck";
        next_action = "Tune/upgrade tracker";
    elseif backend_gain_ratio >= 0.1
        diagnosis = "Backend effective";
        next_action = "Prioritize frontend next";
    else
        diagnosis = "Mixed bottleneck";
        next_action = "Joint tune frontend and backend";
    end

    rows{i,1} = seq;
    rows{i,2} = raw_mae;
    rows{i,3} = kf_mae;
    rows{i,4} = adp_mae;
    rows{i,5} = raw_rmse;
    rows{i,6} = kf_rmse;
    rows{i,7} = adp_rmse;
    rows{i,8} = backend_gain_mae;
    rows{i,9} = backend_gain_rmse;
    rows{i,10} = 100 * backend_gain_ratio;
    rows{i,11} = adapt_gain_mae;
    rows{i,12} = adapt_gain_rmse;
    rows{i,13} = 100 * adapt_gain_ratio;
    rows{i,14} = diagnosis;
    rows{i,15} = next_action;
end

T = cell2table(rows, 'VariableNames', { ...
    'sequence_id', ...
    'raw_mae_deg', 'kf_mae_deg', 'adaptive_mae_deg', ...
    'raw_rmse_deg', 'kf_rmse_deg', 'adaptive_rmse_deg', ...
    'backend_gain_mae_deg', 'backend_gain_rmse_deg', 'backend_gain_mae_pct', ...
    'adaptive_gain_mae_deg', 'adaptive_gain_rmse_deg', 'adaptive_gain_mae_pct', ...
    'diagnosis', 'next_action'});

% Remove empty rows if any
T = T(~cellfun(@isempty, T.sequence_id), :);

writetable(T, out_file);
disp(T);
fprintf('Saved diagnosis: %s\n', out_file);

% Summary line
mean_raw = mean(T.raw_mae_deg, 'omitnan');
mean_kf = mean(T.kf_mae_deg, 'omitnan');
mean_adp = mean(T.adaptive_mae_deg, 'omitnan');
fprintf('Mean MAE summary | Raw=%.3f | KF=%.3f | Adaptive=%.3f\n', mean_raw, mean_kf, mean_adp);
end
