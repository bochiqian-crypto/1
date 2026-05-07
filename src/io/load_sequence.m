function seq = load_sequence(prepared_file)
% load_sequence
% Load one prepared sequence file into a standard struct.

S = load(prepared_file);
if isfield(S, 'seq')
    seq = S.seq;
else
    seq = S;
end

if isfield(seq, 'audio_path') && ischar(seq.audio_path) && ~isfield(seq, 'audio')
    [audio, fs] = audioread(seq.audio_path);
    seq.audio = audio;
    seq.fs = fs;
end
end
