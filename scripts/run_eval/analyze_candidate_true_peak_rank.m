function analyze_candidate_true_peak_rank(tags, tol_deg, out_name)
% analyze_candidate_true_peak_rank
% Analyze true-peak rank in candidate pool for prediction tags.
%
% True peak is defined as candidate with minimum circular error to GT.
% Rank is measured after sorting candidates by score descending.
%
% Inputs:
%   tags    cellstr of prediction tags (default: {'nn_srp_e03_cand','nn_srp_e03_hybrid_phys_v1'})
%   tol_deg tolerance to count GT covered by candidate pool (default: 8 deg)
%   out_name output csv stem (default: candidate_true_peak_rank)

if nargin < 1 || isempty(tags)
    tags = {'nn_srp_e03_cand', 'nn_srp_e03_hybrid_phys_v1'};
end
if nargin < 2 || isempty(tol_deg), tol_deg = 8; end
if nargin < 3 || isempty(out_name), out_name = 'candidate_true_peak_rank'; end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
addpath(genpath(fullfile(root_dir, 'src')));
addpath(fullfile(root_dir, 'configs', 'data'));

data_cfg = locata_main();
index_file = fullfile(root_dir, data_cfg.index_file);
T = load_sequence_index(index_file);
T = T(strcmpi(T.dataset_name, 'locata') & strcmpi(T.split, data_cfg.subset), :);
T = T(contains(lower(T.sequence_id), '_dicit'), :);
if isempty(T), error('No LOCATA dicit sequences found in index.'); end

rows = {};
r = 0;
for it = 1:numel(tags)
    tag = char(tags{it});
    pred_dir = fullfile(root_dir, 'results', 'predictions', tag);
    if exist(pred_dir, 'dir') ~= 7
        warning('Prediction tag not found: %s', tag);
        continue;
    end
    for i = 1:height(T)
        seq = load_sequence(char(T.prepared_file(i)));
        seq_id = char(T.sequence_id(i));
        f = fullfile(pred_dir, [seq_id '_' tag '.mat']);
        if exist(f, 'file') ~= 2
            warning('Missing file: %s', f);
            continue;
        end
        S = load(f, 'result');
        pred = S.result.pred;
        if ~isfield(pred, 'cand_az') || ~isfield(pred, 'cand_score')
            warning('No candidate fields in %s', f);
            continue;
        end

        cand_az = pred.cand_az;
        cand_score = pred.cand_score;
        gt = seq.gt.azimuth(:);
        N = min([size(cand_az,1), size(cand_score,1), numel(gt)]);
        cand_az = cand_az(1:N, :);
        cand_score = cand_score(1:N, :);
        gt = gt(1:N);

        n_valid = 0;
        n_cover = 0;
        n_hit1 = 0; n_hit3 = 0; n_hit5 = 0;
        rank_vals = [];
        min_err_vals = [];
        n_cand_vals = [];

        for k = 1:N
            if ~isfinite(gt(k)), continue; end
            ca = cand_az(k, :);
            cs = cand_score(k, :);
            m = isfinite(ca) & isfinite(cs);
            ca = ca(m);
            cs = cs(m);
            if isempty(ca), continue; end
            n_valid = n_valid + 1;
            n_cand_vals(end+1,1) = numel(ca); %#ok<AGROW>

            e = abs(rad2deg(wrap_to_pi_local(ca(:) - gt(k))));
            [emin, idx_true] = min(e);
            min_err_vals(end+1,1) = emin; %#ok<AGROW>
            if emin <= tol_deg
                n_cover = n_cover + 1;
            end

            [~, ord] = sort(cs(:), 'descend');
            rank_k = find(ord == idx_true, 1);
            rank_vals(end+1,1) = rank_k; %#ok<AGROW>

            if rank_k <= 1, n_hit1 = n_hit1 + 1; end
            if rank_k <= 3, n_hit3 = n_hit3 + 1; end
            if rank_k <= 5, n_hit5 = n_hit5 + 1; end
        end

        r = r + 1;
        rows(r,:) = { ...
            string(tag), string(seq_id), ...
            n_valid, ...
            mean(n_cand_vals, 'omitnan'), ...
            mean(min_err_vals, 'omitnan'), ...
            n_cover / max(n_valid,1), ...
            mean(rank_vals, 'omitnan'), ...
            median(rank_vals, 'omitnan'), ...
            n_hit1 / max(n_valid,1), ...
            n_hit3 / max(n_valid,1), ...
            n_hit5 / max(n_valid,1) ...
            }; %#ok<AGROW>
    end
end

R = cell2table(rows, 'VariableNames', { ...
    'tag','sequence_id','n_valid_frames','avg_num_candidates', ...
    'avg_min_err_deg','cover_ratio_tol','avg_true_rank','median_true_rank', ...
    'hit1_ratio','hit3_ratio','hit5_ratio'});
if isempty(R)
    error('No rows generated.');
end

G = groupsummary(R, 'tag', 'mean', { ...
    'n_valid_frames','avg_num_candidates','avg_min_err_deg','cover_ratio_tol', ...
    'avg_true_rank','median_true_rank','hit1_ratio','hit3_ratio','hit5_ratio'});
G.Properties.VariableNames = strrep(G.Properties.VariableNames, 'mean_', '');

out_dir = fullfile(root_dir, 'results', 'metrics', 'candidate_rank');
if exist(out_dir, 'dir') ~= 7, mkdir(out_dir); end
detail_csv = fullfile(out_dir, [out_name '_detail.csv']);
summary_csv = fullfile(out_dir, [out_name '_summary.csv']);
writetable(R, detail_csv);
writetable(G, summary_csv);

disp(G);
fprintf('Saved detail: %s\n', detail_csv);
fprintf('Saved summary: %s\n', summary_csv);
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2*pi) - pi;
end

