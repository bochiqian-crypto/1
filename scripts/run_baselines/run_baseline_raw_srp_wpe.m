function run_baseline_raw_srp_wpe()
% run_baseline_raw_srp_wpe
% Convenience wrapper for E02: run raw SRP on WPE-processed audio tree.

cfg = struct();
cfg.wpe_audio_root = fullfile('data', 'wpe_audio', 'locata');
run_baseline_raw_srp(cfg, 'raw_srp_wpe');
end

