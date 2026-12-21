function out = lastCols(x, n)
% last n non-NaN values of each row, right-aligned (NaN-padded on the left)
out = NaN(size(x, 1), n);
for r = 1:size(x, 1)
    v = x(r, ~isnan(x(r, :)));
    v = v(max(1, end-n+1):end);
    out(r, end-numel(v)+1:end) = v;
end
end
