function x = padCols(x, n)
% truncate or NaN-pad x to exactly n columns
if size(x, 2) >= n
    x = x(:, 1:n);
else
    x(:, end+1:n) = NaN;
end
end
