function out = blockAlign(x, blocks, seg_lens)
% segments [block 1 start, block 1 end, block 2 start] of lengths seg_lens:
% starts are aligned to the block's first trial, the end to its last trial,
% each padded to its length, then concatenated -> rounds x sum(seg_lens)
bl = cell(1, 2);
for b = 1:2
    xb = x;
    xb(blocks ~= b) = NaN;
    bl{b} = getBlockData(xb);
end
segs = {padCols(bl{1}, seg_lens(1)), lastCols(bl{1}, seg_lens(2)), padCols(bl{2}, seg_lens(3))};
out = NaN(max(cellfun(@(s) size(s, 1), segs)), sum(seg_lens));
c0 = 0;
for s = 1:3
    out(1:size(segs{s}, 1), c0 + (1:seg_lens(s))) = segs{s};
    c0 = c0 + seg_lens(s);
end
end
