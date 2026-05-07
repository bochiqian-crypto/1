function clone_prediction_tag_flip180(src_tag, dst_tag)
% clone_prediction_tag_flip180
% Copy prediction mats from src_tag to dst_tag with azimuth candidates rotated by 180 deg.

if nargin < 1 || isempty(src_tag)
    error('src_tag is required.');
end
if nargin < 2 || isempty(dst_tag)
    dst_tag = [src_tag '_flip180'];
end

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(this_dir));
src_dir = fullfile(root_dir, 'results', 'predictions', src_tag);
dst_dir = fullfile(root_dir, 'results', 'predictions', dst_tag);
if exist(src_dir, 'dir') ~= 7
    error('Source prediction directory not found: %s', src_dir);
end
if exist(dst_dir, 'dir') ~= 7
    mkdir(dst_dir);
end

F = dir(fullfile(src_dir, ['*_' src_tag '.mat']));
if isempty(F)
    warning('No prediction files found under %s', src_dir);
    return;
end

for i = 1:numel(F)
    in_file = fullfile(src_dir, F(i).name);
    S = load(in_file, 'result');
    R = S.result;
    if isfield(R, 'pred')
        if isfield(R.pred, 'azimuth')
            R.pred.azimuth = wrap_to_pi_local(R.pred.azimuth + pi);
        end
        if isfield(R.pred, 'cand_az')
            R.pred.cand_az = wrap_to_pi_local(R.pred.cand_az + pi);
        end
        if isfield(R.pred, 'raw_top1_az')
            R.pred.raw_top1_az = wrap_to_pi_local(R.pred.raw_top1_az + pi);
        end
    end
    R.method_name = dst_tag;

    out_name = strrep(F(i).name, ['_' src_tag '.mat'], ['_' dst_tag '.mat']);
    out_file = fullfile(dst_dir, out_name);
    result = R; %#ok<NASGU>
    save(out_file, 'result', '-v7');
    fprintf('Saved: %s\n', out_file);
end
fprintf('Done flip180 clone: %s -> %s\n', src_tag, dst_tag);
end

function a = wrap_to_pi_local(a)
a = mod(a + pi, 2 * pi) - pi;
end
