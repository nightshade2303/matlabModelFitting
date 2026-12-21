function [rew, sw, dist] = blockMeasures(ds, choice_field, reward_field, block_field, seg_lens)
% per-rat block-aligned reward rate, switch rate and switch distance
% (rats x sum(seg_lens)). switches across segment junctions are NaN
[rew, sw, dist] = deal(NaN(numel(ds), sum(seg_lens)));
for rat = 1:numel(ds)
    ch = blockAlign(ds(rat).(choice_field), ds(rat).(block_field), seg_lens);
    rw = blockAlign(ds(rat).(reward_field), ds(rat).(block_field), seg_lens);
    d = [NaN(size(ch, 1), 1), abs(diff(ch, 1, 2))];
    d(:, cumsum(seg_lens(1:end-1)) + 1) = NaN;
    s = double(d > 0);
    s(isnan(d)) = NaN;
    d(d == 0) = NaN;
    rew(rat, :) = mean(rw, 1, 'omitmissing');
    sw(rat, :) = mean(s, 1, 'omitmissing');
    dist(rat, :) = mean(d, 1, 'omitmissing');
end
end
