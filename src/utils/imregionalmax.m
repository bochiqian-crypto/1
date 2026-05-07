function BW = imregionalmax(A)
% imregionalmax
% Lightweight fallback for Image Processing Toolbox imregionalmax.
% Supports 2D numeric matrices.

if ndims(A) ~= 2
    error('Fallback imregionalmax only supports 2D arrays.');
end

A = double(A);
[nr, nc] = size(A);
BW = true(nr, nc);

for dr = -1:1
    for dc = -1:1
        if dr == 0 && dc == 0
            continue;
        end
        shifted = -inf(nr, nc);
        r_src = max(1, 1-dr):min(nr, nr-dr);
        c_src = max(1, 1-dc):min(nc, nc-dc);
        r_dst = r_src + dr;
        c_dst = c_src + dc;
        shifted(r_dst, c_dst) = A(r_src, c_src);
        BW = BW & (A >= shifted);
    end
end

% Exclude NaN and -Inf locations from maxima
BW(~isfinite(A)) = false;
end
