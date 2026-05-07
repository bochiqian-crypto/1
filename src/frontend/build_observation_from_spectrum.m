function obs = build_observation_from_spectrum(spectrum, peaks, feat)
% build_observation_from_spectrum
% Package frontend outputs into a unified observation struct.

obs = struct();
obs.main_azimuth = NaN;
obs.main_elevation = NaN;
obs.topk_azimuth = peaks.azimuth;
obs.topk_scores = peaks.scores;
obs.peak_gap = NaN;
obs.num_valid_peaks = peaks.count;
obs.spectrum = spectrum;
obs.feat = feat;
end
