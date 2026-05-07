function tune_tracking_from_candidates(raw_tag)
% tune_tracking_from_candidates
% Small grid search for candidate-driven tracking.

if nargin < 1 || isempty(raw_tag)
    raw_tag = 'nn_srp_e03_cand';
end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));

w_score_list = [0.15, 0.35, 0.60];
gate_deg_list = [45, 70, 100];
flip_pen_list = [deg2rad(20), deg2rad(35), deg2rad(55)];

rows = {};
r = 0;
for a = 1:numel(w_score_list)
    for b = 1:numel(gate_deg_list)
        for c = 1:numel(flip_pen_list)
            cfg = struct();
            cfg.w_da = 1.0;
            cfg.w_score = w_score_list(a);
            cfg.gate_deg = gate_deg_list(b);
            cfg.flip_deg = 120;
            cfg.flip_penalty = flip_pen_list(c);

            tag_suffix = sprintf('ws%02d_g%03d_fp%02d', round(100*cfg.w_score), cfg.gate_deg, round(rad2deg(cfg.flip_penalty)));
            out_prefix = ['tune_' tag_suffix];
            fprintf('\n=== Tuning %s ===\n', out_prefix);
            run_tracking_from_candidates(raw_tag, out_prefix, cfg);

            kf_mae = read_mae_from_csv_local(fullfile(root_dir, 'results', 'metrics', ['kf_' out_prefix '_cand'], ['kf_' out_prefix '_cand_metrics.csv']));
            pf_mae = read_mae_from_csv_local(fullfile(root_dir, 'results', 'metrics', ['pf_' out_prefix '_cand'], ['pf_' out_prefix '_cand_metrics.csv']));
            ad_mae = read_mae_from_csv_local(fullfile(root_dir, 'results', 'metrics', ['adaptive_' out_prefix '_cand'], ['adaptive_' out_prefix '_cand_metrics.csv']));

            r = r + 1;
            rows(r,:) = { ...
                string(out_prefix), ...
                cfg.w_score, ...
                cfg.gate_deg, ...
                rad2deg(cfg.flip_penalty), ...
                kf_mae, ...
                pf_mae, ...
                ad_mae, ...
                mean([kf_mae, pf_mae, ad_mae]) ...
                }; %#ok<AGROW>
        end
    end
end

T = cell2table(rows, 'VariableNames', ...
    {'tag','w_score','gate_deg','flip_penalty_deg','kf_mae','pf_mae','adaptive_mae','mean_mae'});
T = sortrows(T, 'mean_mae', 'ascend');

out_dir = fullfile(root_dir, 'results', 'metrics', 'candidate_tuning');
if exist(out_dir, 'dir') ~= 7, mkdir(out_dir); end
out_csv = fullfile(out_dir, ['tuning_summary_' raw_tag '.csv']);
writetable(T, out_csv);
disp(T(1:min(10,height(T)), :));
fprintf('Saved tuning summary: %s\n', out_csv);
end

function m = read_mae_from_csv_local(csv_file)
if exist(csv_file, 'file') ~= 2
    error('Missing metrics file: %s', csv_file);
end
C = readcell(csv_file);
if size(C,2) < 3 || size(C,1) < 2
    error('Invalid metrics csv layout: %s', csv_file);
end
vals = nan(size(C,1)-1,1);
for i = 2:size(C,1)
    v = C{i,3};
    if isnumeric(v)
        vals(i-1) = v;
    else
        vals(i-1) = str2double(string(v));
    end
end
m = mean(vals, 'omitnan');
end
