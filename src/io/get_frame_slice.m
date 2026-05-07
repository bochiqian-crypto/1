function frame = get_frame_slice(seq, frame_idx, cfg)
% get_frame_slice
% Return one frame slice from a prepared sequence.

if ~isfield(cfg, 'frame_len')
    error('get_frame_slice requires cfg.frame_len.');
end

frame = struct();
frame.frame_idx = frame_idx;
frame.timestamp = seq.timestamps(frame_idx);
frame.cfg = cfg;

if isfield(seq, 'timestamps_audio') && numel(seq.timestamps_audio) >= frame_idx
    t_audio = seq.timestamps_audio(frame_idx);
else
    t_audio = frame.timestamp;
end
center_sample = round(t_audio * seq.fs) + 1;
half_len = floor(cfg.frame_len / 2);
i1 = max(1, center_sample - half_len);
i2 = min(size(seq.audio, 1), i1 + cfg.frame_len - 1);
i1 = max(1, i2 - cfg.frame_len + 1);

audio = seq.audio(i1:i2, :);
if size(audio, 1) < cfg.frame_len
    audio = [audio; zeros(cfg.frame_len - size(audio, 1), size(audio, 2))];
end

frame.audio = audio;
frame.sample_range = [i1, i2];
end
