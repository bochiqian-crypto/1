function run_tracking_suite(front_tag, out_prefix)
% run_tracking_suite
% Unified tracker launcher for a given frontend prediction tag.
%
% Example:
%   run_tracking_suite('nn_srp_e06', 'e06')

if nargin < 1 || isempty(front_tag)
    front_tag = 'raw_srp';
end
if nargin < 2 || isempty(out_prefix)
    out_prefix = char(front_tag);
end

run_baseline_kf(front_tag, ['kf_' out_prefix]);
run_baseline_pf(front_tag, ['pf_' out_prefix]);
run_main_adaptive_v1(front_tag, ['adaptive_' out_prefix]);
end

