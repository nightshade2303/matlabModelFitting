% setupPairGrid.m
% Parameter-grid reward landscape, stage 1 (setup).
%
% design = 'pair':   for every pair of the model's free params, the pair is
%                    varied over an n_grid x n_grid linear grid.
% design = 'single': every free param is varied on its own over n_grid
%                    linear values (a 1D sweep).
% range_mode = 'bounds': each param spans its full model bounds.
% range_mode = 'pct':    each param spans the pct(1)-pct(2) percentiles of
%                        the rats' weekly fits (pooled over cohorts and weeks).
% The other params are held at the pooled median of the weekly fits. Each
% grid point is simulated on the same n_rounds sessions (common random
% numbers) in each environment.
%
% PC designs: grids in the PC space of the rat fits (ub + sb pooled, free
% params that vary across fits, z-scored). pc_source sets the fits in the
% PCA: 'expert' = expert fits of expertRats only (the same PCA as
% paramCorrelations.m); 'expert+weekly' = those plus the weekly fits in
% weekly_dirs (each fit one row). Each PC spans +/- pc_nsd SD of the
% scores, or, with pc_range set, a fixed range in PC-score units (one common
% width, a centre per PC; run folder 'pcw<width>'); the PCs not varied stay
% at 0, i.e. params at the pooled means.
% Params are mapped back with pcScoresToParams and clipped to the model
% bounds (the setup prints where clipping starts).
% design = 'pc':     every PC in pc_list on its own, n_grid linear values.
% design = 'pcpair': every PC pair in pc_pairs on an n_grid x n_grid grid.
% design = 'pc3':    every PC triple in pc_triples on an n_grid^3 cube.
% For these designs "pair" k in pairs is PC k (or PC pair/triple k), not a param.
%
% This script computes the ranges, the grids and the sessions, saves them to
% <run folder>/setup.mat and writes <run folder>/submit_pairGrid.sh. Then:
%   bash <run folder>/submit_pairGrid.sh       (one Slurm array per env)
%   S = mergePairGrid(runDir, 'unstr');        (after the jobs finish)
%   S = mergePairGrid(runDir, 'str');
%
% Work split: each pair's grid is cut into n_chunks strips of
% n_grid/n_chunks rows of param A x all n_grid values of param B (for
% 'single': n_grid/n_chunks values of the one param). One array task
% simulates one strip (runPairGridChunk): task id -> pair = ceil(id/n_chunks),
% chunk = mod(id-1, n_chunks)+1. For 'single', "pair" k is the k-th free param.
% For 'pc3' a chunk is instead a contiguous block of n_grid^3/n_chunks linear
% indices of the cube (first PC fastest).

%% paths

codedir = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/code/';
simdir  = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/output/sim/';
fitroot = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/output/r_fits/';
addpath([codedir 'HelperFunctions/']);

%% settings

simModel = "Qdghl";

% weekly fits that set the ranges and the fixed (median) values
weekly_dirs  = {[fitroot '20261114_allblock_weekly_unstr_rats/20261119_B_Qdghl/'], ... % ub (was 20261115_B_Qdghl, same fits)
                [fitroot '20261114_allblock_weekly_str_rats/20261119_B_Qdghl/']};      % sb
% expert fits of the same rats: only for comparison (printed table)
expert_dirs  = {[fitroot '20261114_allblock_unstr_rats/20261115_B_Qdghl/'], ...
                [fitroot '20261114_allblock_str_rats/20261115_B_Qdghl/']};
cohort_names = {'ub', 'sb'};

% weekly_unstr_rats without Giratina (weeks 1 and 6 are NaN) and weekly_str_rats
% (lists from HelperFunctions/generateRatFitParams.m)
rats_ub = {'Ivysaur', 'Jigglypuff', 'Lugia', 'Quaxly', 'Sableye', 'Torchic', ...
           'Uxie', 'Vanillish', 'Whismur', 'Yamper', 'Zorua'};
rats_sb = {'HSB_F_006', 'HSB_F_007', 'HSB_F_008', 'HSB_F_009', 'HSB_F_010', ...
           'HSB_F_012', 'HSB_F_014'};
cohort_rats = {rats_ub, rats_sb};
expected_n  = [88 56];          % 11 x 8 weeks, 7 x 8 weeks; error if the counts differ
fit_opts = struct('max_nll_per_trial', log(4));
pct = [5 95];                   % percentiles that set each param's range (range_mode 'pct')

% design, range, sessions and work split (defaults; set any of design,
% range_mode, n_rounds, n_chunks, run_suffix before running the script to override,
% e.g.  design = 'single'; n_rounds = 1000; n_chunks = 10; run_suffix = '_1000s'; setupPairGrid)
if ~exist('range_mode', 'var'), range_mode = 'bounds'; end  % 'bounds' = full model bounds, 'pct' = rat pct(1)-pct(2) percentiles
if ~exist('design', 'var'),     design     = 'pair';   end  % 'pair' = all pairs on n_grid x n_grid; 'single' = one param at a time
                                                            % 'pc' = one PC at a time; 'pcpair' = PC pairs on n_grid x n_grid
                                                            % 'pc3' = PC triples on an n_grid^3 cube
is_pc = ismember(design, {'pc', 'pcpair', 'pc3'});

% PC designs (set before running to override)
if ~exist('pc_list', 'var'),  pc_list  = 1:7;               end  % PCs swept on their own ('pc')
if ~exist('pc_pairs', 'var'), pc_pairs = [1 2; 1 3; 2 3];   end  % PC pairs on a 2D grid ('pcpair')
if ~exist('pc_triples', 'var'), pc_triples = [1 2 3];       end  % PC triples on a 3D grid ('pc3')
if ~exist('pc_nsd', 'var'),   pc_nsd   = 3;                 end  % each PC spans +/- pc_nsd SD of the rat scores
if ~exist('pc_source', 'var'), pc_source = 'expert+weekly'; end  % fits in the PCA: 'expert' or 'expert+weekly'
if ~exist('pc_range', 'var'),  pc_range = [];               end  % fixed grid range in PC-score units instead of
                                                                 % +/- pc_nsd SD: n_pc x 2 [lo hi], one row per PC
                                                                 % (NaN rows for PCs not gridded); the PCs gridded
                                                                 % must share one width (range_mode 'pcw<width>')
                                                                 % [] = +/- pc_nsd SD of each PC's scores
assert(ismember(pc_source, {'expert', 'expert+weekly'}), 'pc_source must be ''expert'' or ''expert+weekly''');
expected_n_expert = [14 9];     % expert rats per cohort (ub, sb) after the expertRats filter

% grid
switch design
    case 'pair'
        n_grid   = 100;         % values per param
        if ~exist('n_chunks', 'var'), n_chunks = 10; end  % strips per pair (array tasks per pair); 1000 sets per task
    case 'single'
        n_grid   = 1000;        % values per param
        if ~exist('n_chunks', 'var'), n_chunks = 1; end   % one task per param; 1000 sets per task
    case 'pc'
        n_grid   = 1000;        % values per PC
        if ~exist('n_chunks', 'var'), n_chunks = 10; end  % 100 sets per task (~11 min at 1000 sessions)
    case 'pcpair'
        n_grid   = 100;         % values per PC
        if ~exist('n_chunks', 'var'), n_chunks = 100; end % one row = 100 sets per task (~11 min at 1000 sessions)
    case 'pc3'
        n_grid   = 50;          % values per PC (50^3 = 125000 sets per triple)
        if ~exist('n_chunks', 'var'), n_chunks = 500; end % 250 sets per task (~31 min at 1000 sessions)
    otherwise
        error('design must be ''pair'', ''single'', ''pc'', ''pcpair'' or ''pc3''');
end
if is_pc && ~isempty(pc_range)
    % fixed score box: one common width over the PCs given (checked against the PCs used below)
    assert(size(pc_range, 2) == 2, 'pc_range must be n_pc x 2 [lo hi] in PC-score units');
    rr = all(isfinite(pc_range), 2);
    assert(any(rr) && all(pc_range(rr, 2) > pc_range(rr, 1)), 'pc_range needs at least one row with lo < hi');
    pc_w = pc_range(rr, 2) - pc_range(rr, 1);
    assert(max(pc_w) - min(pc_w) < 1e-9, 'pc_range rows must share one width (got %s)', mat2str(pc_w', 4));
    range_mode = sprintf('pcw%g', pc_w(1));   % PC scores, fixed box of this width (also in the run folder name)
    if strcmp(pc_source, 'expert+weekly'), range_mode = [range_mode '_ew']; end
elseif is_pc
    range_mode = sprintf('pc%gsd', pc_nsd);   % PC scores, +/- pc_nsd SD (also in the run folder name)
    if strcmp(pc_source, 'expert+weekly'), range_mode = [range_mode '_ew']; end
else
    assert(ismember(range_mode, {'bounds', 'pct'}), 'range_mode must be ''bounds'' or ''pct''');
end

% environments (pure = false: the environment as run in the task, see generateRProbSet)
envs      = {'unstr', 'str'};
pure      = false;
n_arms    = 4;
if ~exist('n_rounds', 'var')                        % sessions per parameter combination
    if is_pc, n_rounds = 1000; else, n_rounds = 100; end
end
                                % (task time scales with n_rounds x sets per task: ~0.66 s/set at 100;
                                %  keep a task under the 1.5 h limit of rPairGrid_submit.sh via n_chunks)
n_trials_per_block = 150;
n_blocks_per_round = 2;
env_seed  = 3;                  % seed for the sessions (same sessions for every combination)
sim_seed  = 2;                  % seed for the simulations (reset before every combination)

% Slurm
max_concurrent = 100;           % array throttle (%N)
submit_script  = [codedir 'rPairGrid_submit.sh'];

if strcmp(design, 'pc3')
    assert(mod(n_grid^3, n_chunks) == 0, 'n_grid^3 must be a multiple of n_chunks');
else
    assert(mod(n_grid, n_chunks) == 0, 'n_grid must be a multiple of n_chunks');
end

%% run folder

[run_tag, job_prefix] = gridRunTag(design);
if ~exist('run_suffix', 'var'), run_suffix = ''; end   % e.g. '_1000s'
runFolder = sprintf('%s_%s_%s_%s%s', char(datetime("now","Format","yyyyMMdd")), run_tag, range_mode, simModel, run_suffix);
runDir = fullfile(simdir, runFolder);
if exist(fullfile(runDir, 'setup.mat'), 'file') == 2
    error('%s already exists; delete it or change runFolder first', fullfile(runDir, 'setup.mat'));
end

%% model and weekly fits

[algo, model_bnds, param_names, free_mask] = modelParamBounds(char(simModel));
free_params = find(free_mask);
n_params = size(model_bnds, 2);

[fit_params, cohort, fit_info] = loadFitParams(weekly_dirs, fit_opts);
kept_info = fit_info(~fit_info.excluded, :);
sel = false(height(kept_info), 1);
for c = 1 : numel(weekly_dirs)
    in_c = kept_info.cohort == c;
    missing = setdiff(cohort_rats{c}, unique(kept_info.rat(in_c)));
    if ~isempty(missing)
        error('%s rats with no kept weekly fits: %s', cohort_names{c}, strjoin(missing, ', '));
    end
    sel = sel | (in_c & ismember(kept_info.rat, cohort_rats{c}));
end
bad = fit_info(fit_info.excluded & ismember(fit_info.rat, [rats_ub rats_sb]), :);
for k = 1 : height(bad)
    fprintf('excluded: %s (%s) week %d: %s\n', bad.rat(k), cohort_names{bad.cohort(k)}, bad.group(k), bad.reason(k));
end
fit_params = fit_params(sel, :);
cohort     = cohort(sel);
fits_used  = kept_info(sel, :);
n_per_cohort = histcounts(cohort, 0.5:1:numel(weekly_dirs)+0.5);
fprintf('Weekly fits used: %s\n', strjoin(compose('%s %d', string(cohort_names(:)), n_per_cohort(:)), ', '));
assert(isequal(n_per_cohort, expected_n), 'expected %s fits per cohort, got %s', ...
    mat2str(expected_n), mat2str(n_per_cohort));

%% ranges, fixed values, grids, pairs

rat_pct = prctile(fit_params(:, free_params), pct, 1);         % 2 x n_free, for reference
pc = [];                                                       % PC space (PC designs only)
if ~is_pc
% ---- raw-param designs ('pair', 'single') ----
if strcmp(range_mode, 'bounds')
    p_rng = model_bnds(:, free_params);
else
    p_rng = rat_pct;
    p_rng(1,:) = max(p_rng(1,:), model_bnds(1, free_params));  % clip to model bounds
    p_rng(2,:) = min(p_rng(2,:), model_bnds(2, free_params));
end
collapsed = free_params(p_rng(1,:) >= p_rng(2,:));
if ~isempty(collapsed)
    error('Range collapses to one value for: %s', strjoin(param_names(collapsed), ', '));
end

fixed = model_bnds(1, :);                                      % fixed params at their value
fixed(free_params) = median(fit_params(:, free_params), 1);

range_bnds = repmat(fixed, 2, 1);                              % 2 x n_params, fixed params lb == ub
range_bnds(:, free_params) = p_rng;

grids = NaN(n_params, n_grid);
for k = 1 : numel(free_params)
    grids(free_params(k), :) = linspace(p_rng(1,k), p_rng(2,k), n_grid);
end
if strcmp(design, 'pair')
    pairs = nchoosek(free_params, 2);                          % n_pairs x 2 param indices
else
    pairs = free_params(:);                                    % n_free x 1 param indices
end
n_pairs = size(pairs, 1);
n_tasks = n_pairs * n_chunks;
n_dim   = size(pairs, 2);

fprintf('\nrange_mode %s, design %s\n', range_mode, design);
fprintf('%-11s %8s %8s %8s %8s   %s\n', 'param', 'grid lo', sprintf('rat p%d', pct(1)), 'median', ...
    sprintf('rat p%d', pct(2)), 'grid hi');
for k = 1 : numel(free_params)
    p = free_params(k);
    fprintf('%-11s %8.3f %8.3f %8.3f %8.3f   %8.3f\n', param_names(p), p_rng(1,k), rat_pct(1,k), ...
        fixed(p), rat_pct(2,k), p_rng(2,k));
end
if n_dim == 2, unit_name = 'pairs'; else, unit_name = 'params'; end
fprintf('%d %s x %s grid = %d combinations per env; %d tasks per env\n', n_pairs, ...
    unit_name, strjoin(repmat({num2str(n_grid)}, 1, n_dim), ' x '), n_pairs*n_grid^n_dim, n_tasks);

% comparison: where the expert fits of the same rats sit in these ranges

[e_params, ~, e_info] = loadFitParams(expert_dirs, fit_opts);
e_info = e_info(~e_info.excluded, :);
e_sel = false(height(e_info), 1);
for c = 1 : numel(expert_dirs)
    e_sel = e_sel | (e_info.cohort == c & ismember(e_info.rat, cohort_rats{c}));
end
e_params = e_params(e_sel, :);
e_info   = e_info(e_sel, :);
e_pos = (e_params(:, free_params) - p_rng(1,:)) ./ (p_rng(2,:) - p_rng(1,:)); % 0 = low pct, 1 = high pct

fprintf('\nExpert fits, position in range (0 = grid lo, 1 = grid hi, * = outside):\n');
fprintf('%-11s %-3s%s\n', 'rat', '', sprintf('%11s', param_names(free_params)));
for r = 1 : height(e_info)
    s = '';
    for k = 1 : numel(free_params)
        if e_pos(r,k) < 0 || e_pos(r,k) > 1, m = '*'; else, m = ' '; end
        s = [s sprintf('%10.2f%s', e_pos(r,k), m)]; %#ok<AGROW>
    end
    fprintf('%-11s %-3s%s\n', e_info.rat(r), cohort_names{e_info.cohort(r)}, s);
end
fprintf('%d/%d expert fits inside the range on all %d params\n', ...
    sum(all(e_pos >= 0 & e_pos <= 1, 2)), height(e_info), numel(free_params));
expert = struct('params', e_params, 'info', e_info, 'pos_in_range', e_pos, 'dirs', {expert_dirs});

else
% ---- PC designs ('pc', 'pcpair'): PC space of the expert fits ----
% Same rats and PCA as paramCorrelations.m (readRatFits keeps expertRats
% only; loadFitParams keeps every usable fit, so filter here).
[e_all, ~, e_info] = loadFitParams(expert_dirs, fit_opts);
e_info = e_info(~e_info.excluded, :);
e_sel = false(height(e_info), 1);
for c = 1 : numel(expert_dirs)
    e_sel = e_sel | (e_info.cohort == c & ismember(e_info.rat, expertRats(cohort_names{c})));
end
if any(~e_sel)
    fprintf('Expert fits not in expertRats, left out of the PCA: %s\n', strjoin(e_info.rat(~e_sel), ', '));
end
e_all  = e_all(e_sel, :);
e_info = e_info(e_sel, :);
n_expert = histcounts(e_info.cohort, 0.5:1:numel(expert_dirs)+0.5);
fprintf('Expert fits in the PCA: %s\n', strjoin(compose('%s %d', string(cohort_names(:)), n_expert(:)), ', '));
assert(isequal(n_expert, expected_n_expert), 'expected %s expert rats per cohort, got %s', ...
    mat2str(expected_n_expert), mat2str(n_expert));

% fits in the PCA: expert rows first, then (expert+weekly) the weekly fits
n_e = height(e_info);
if strcmp(pc_source, 'expert+weekly')
    A_all    = [e_all; fit_params];
    a_rat    = [e_info.rat; fits_used.rat];
    a_cohort = [e_info.cohort; fits_used.cohort];
    a_source = [repmat("expert", n_e, 1); repmat("weekly", height(fits_used), 1)];
    a_week   = [NaN(n_e, 1); fits_used.group];
else
    A_all    = e_all;
    a_rat    = e_info.rat;
    a_cohort = e_info.cohort;
    a_source = repmat("expert", n_e, 1);
    a_week   = NaN(n_e, 1);
end

% PCA params: free params that vary across the fits, without q0
varies = std(A_all(:, free_params), 0, 1) > 0;
pc_param_idx = free_params(varies & ~strcmpi(param_names(free_params), 'q0'));
P = A_all(:, pc_param_idx);
[pc_coeff, pc_score, pc_latent, ~, pc_explained] = pca(zscore(P));
n_pc = size(pc_coeff, 2);

pc = struct;
pc.param_idx    = pc_param_idx;            % model param index of each PCA param (rows of coeff)
pc.param_names  = param_names(pc_param_idx);
pc.mu           = mean(P, 1);              % z-scoring, as zscore()
pc.sd           = std(P, 0, 1);
pc.coeff        = pc_coeff;                % params x PCs
pc.score        = pc_score;                % fits x PCs (rows as rats/source/week)
pc.latent       = pc_latent;               % score variance per PC
pc.explained    = pc_explained;
pc.nsd          = pc_nsd;
pc.source_mode  = pc_source;               % 'expert' or 'expert+weekly'
pc.rats         = a_rat;
pc.cohort       = a_cohort;                % index into cohort_names
pc.source       = a_source;                % "expert" or "weekly" per row
pc.week         = a_week;                  % week of a weekly fit, NaN for expert
pc.cohort_names = cohort_names;
pc.dirs         = expert_dirs;
if strcmp(pc_source, 'expert+weekly'), pc.dirs = [expert_dirs weekly_dirs]; end

% PCA params at their pooled mean (all scores 0); other free params (none
% for Qdghl) at their pooled mean; fixed params at their model value
fixed = model_bnds(1, :);
fixed(pc_param_idx) = pc.mu;
other = setdiff(free_params, pc_param_idx);
fixed(other) = mean(A_all(:, other), 1);
% PCA params keep the model bounds, so computeFitnessLandscape treats them
% as free; the rest are fixed (lb == ub)
range_bnds = repmat(fixed, 2, 1);
range_bnds(:, pc_param_idx) = model_bnds(:, pc_param_idx);

fprintf('\nPCA of %d fits (%d expert, %d weekly), %d params (z-scored)\n', size(P, 1), ...
    sum(a_source == "expert"), sum(a_source == "weekly"), numel(pc_param_idx));
fprintf('%-11s %9s %9s%s\n', 'param', 'mean', 'sd', sprintf('%8s', "PC" + (1:n_pc)));
for j = 1 : numel(pc_param_idx)
    fprintf('%-11s %9.4f %9.4f%s\n', pc.param_names(j), pc.mu(j), pc.sd(j), sprintf('%8.3f', pc_coeff(j, :)));
end
fprintf('%-31s%s\n', 'variance explained (%)', sprintf('%8.1f', pc_explained));
fprintf('%-31s%s\n', 'score SD', sprintf('%8.3f', sqrt(pc_latent)));
if ~isempty(other)
    fprintf('Free params outside the PCA, held at the pooled mean: %s\n', strjoin(param_names(other), ', '));
end

% grids: rows = PCs, each +/- pc_nsd SD of its scores, or the fixed score
% range of pc_range where given
grids = NaN(n_pc, n_grid);
for k = 1 : n_pc
    if ~isempty(pc_range) && k <= size(pc_range, 1) && all(isfinite(pc_range(k, :)))
        grids(k, :) = linspace(pc_range(k, 1), pc_range(k, 2), n_grid);
    else
        grids(k, :) = linspace(-pc_nsd, pc_nsd, n_grid) * sqrt(pc_latent(k));
    end
end
pc.range = grids(:, [1 end]);              % grid limits per PC (score units)
if ~isempty(pc_range), pc.nsd = NaN; end   % no SD range: the grid is a fixed score box
if strcmp(design, 'pc')
    pairs = pc_list(:);                                        % n_pcs x 1 PC indices
elseif strcmp(design, 'pc3')
    pairs = pc_triples;                                        % n_triples x 3 PC indices
    assert(size(pairs, 2) == 3 && all(arrayfun(@(r) numel(unique(pairs(r,:))) == 3, 1:size(pairs,1))), ...
        'pc_triples must be n x 3 with three different PCs per row');
else
    pairs = pc_pairs;                                          % n_pairs x 2 PC indices
    assert(size(pairs, 2) == 2 && all(pairs(:,1) ~= pairs(:,2)), 'pc_pairs must be n x 2 with two different PCs per row');
end
assert(all(pairs(:) >= 1 & pairs(:) <= n_pc & pairs(:) == round(pairs(:))), 'PCs must be integers in 1..%d', n_pc);
if ~isempty(pc_range)
    pcs_g = unique(pairs(:))';
    assert(size(pc_range, 1) >= max(pcs_g) && all(isfinite(pc_range(pcs_g, :)), 'all'), ...
        'pc_range must give [lo hi] for every PC gridded (%s)', mat2str(pcs_g));
end
n_pairs = size(pairs, 1);
n_tasks = n_pairs * n_chunks;
n_dim   = size(pairs, 2);

% clipping to the model bounds: along each PC used (other PCs at 0), the SD
% at which each param first leaves its bounds, below / above 0
pcs_used = unique(pairs(:))';
onset = strings(numel(pc_param_idx), numel(pcs_used));
pc.clip_frac_1d = NaN(1, n_pc);                                % fraction of the 1D line clipped
for a = 1 : numel(pcs_used)
    k = pcs_used(a);
    t_sd = grids(k, :)' / sqrt(pc_latent(k));                  % this PC's grid in SD units
    sc = zeros(n_grid, n_pc);
    sc(:, k) = grids(k, :)';
    [~, clp, raw] = pcScoresToParams(sc, pc, fixed, model_bnds);
    pc.clip_frac_1d(k) = mean(clp);
    out = raw(:, pc_param_idx) < model_bnds(1, pc_param_idx) | raw(:, pc_param_idx) > model_bnds(2, pc_param_idx);
    for j = 1 : numel(pc_param_idx)
        lo = t_sd(out(:, j) & t_sd < 0);
        hi = t_sd(out(:, j) & t_sd > 0);
        s_lo = "-"; s_hi = "-";
        if ~isempty(lo), s_lo = sprintf('%.2f', max(lo)); end
        if ~isempty(hi), s_hi = sprintf('+%.2f', min(hi)); end
        onset(j, a) = s_lo + " / " + s_hi;
    end
end
fprintf('\nGrid per PC: %s\n', strjoin(compose('PC%d [%+.2f, %+.2f] (%+.2f to %+.2f SD)', [pcs_used; ...
    grids(pcs_used, 1)'; grids(pcs_used, end)'; grids(pcs_used, 1)' ./ sqrt(pc_latent(pcs_used))'; ...
    grids(pcs_used, end)' ./ sqrt(pc_latent(pcs_used))']'), ', '));
fprintf('Clipping along each PC (others at 0): SD where each param leaves its bounds, below / above 0 (- = within the grid)\n');
fprintf('%-11s%s\n', 'param', sprintf('%16s', "PC" + pcs_used));
for j = 1 : numel(pc_param_idx)
    fprintf('%-11s%s\n', pc.param_names(j), sprintf('%16s', onset(j, :)));
end
fprintf('%-11s%s\n', '% clipped', sprintf('%16.1f', 100*pc.clip_frac_1d(pcs_used)));
pc.clip_frac_2d = NaN(n_pairs, 1);                             % fraction of each 2D grid clipped
if n_dim == 2
    [IA, IB] = ndgrid(1:n_grid, 1:n_grid);
    for q = 1 : n_pairs
        sc = zeros(numel(IA), n_pc);
        sc(:, pairs(q,1)) = grids(pairs(q,1), IA(:))';
        sc(:, pairs(q,2)) = grids(pairs(q,2), IB(:))';
        [~, clp] = pcScoresToParams(sc, pc, fixed, model_bnds);
        pc.clip_frac_2d(q) = mean(clp);
        fprintf('PC%d x PC%d: %.1f%% of the %d x %d grid clipped\n', pairs(q,1), pairs(q,2), ...
            100*pc.clip_frac_2d(q), n_grid, n_grid);
    end
end
pc.clip_frac_3d = NaN(n_pairs, 1);                             % fraction of each 3D cube clipped
if n_dim == 3
    [IA, IB, IC] = ndgrid(1:n_grid, 1:n_grid, 1:n_grid);
    for q = 1 : n_pairs
        sc = zeros(numel(IA), n_pc);
        sc(:, pairs(q,1)) = grids(pairs(q,1), IA(:))';
        sc(:, pairs(q,2)) = grids(pairs(q,2), IB(:))';
        sc(:, pairs(q,3)) = grids(pairs(q,3), IC(:))';
        [~, clp] = pcScoresToParams(sc, pc, fixed, model_bnds);
        pc.clip_frac_3d(q) = mean(clp);
        fprintf('PC%d x PC%d x PC%d: %.1f%% of the %d^3 cube clipped\n', pairs(q,1), pairs(q,2), ...
            pairs(q,3), 100*pc.clip_frac_3d(q), n_grid);
    end
    clear IA IB IC sc clp
end

fprintf('\nrange_mode %s, design %s\n', range_mode, design);
switch n_dim
    case 1, unit_name = 'PCs';
    case 2, unit_name = 'PC pairs';
    case 3, unit_name = 'PC triples';
end
fprintf('%d %s x %s grid = %d combinations per env; %d tasks per env\n', n_pairs, ...
    unit_name, strjoin(repmat({num2str(n_grid)}, 1, n_dim), ' x '), n_pairs*n_grid^n_dim, n_tasks);

% corners of each grid: params are linear in the scores, so if every corner
% is within the model bounds, no point of the grid is clipped
corners = dec2bin(0 : 2^n_dim - 1) - '0' + 1;                 % 2^n_dim x n_dim, 1 = lo, 2 = hi
for q = 1 : n_pairs
    sc = zeros(size(corners, 1), n_pc);
    for d = 1 : n_dim
        lims = grids(pairs(q,d), [1 end]);
        sc(:, pairs(q,d)) = lims(corners(:, d))';
    end
    [~, clp_c] = pcScoresToParams(sc, pc, fixed, model_bnds);
    fprintf('%s: %d/%d grid corners within the model bounds\n', strjoin("PC" + pairs(q,:), ' x '), ...
        nnz(~clp_c), size(corners, 1));
end

% where the expert rats (rows 1..n_e of pc_score) sit on the PCs used;
% outside = beyond the grid limits of that PC (for +/- pc_nsd SD grids, |SD| > pc_nsd)
z_all = pc_score ./ sqrt(pc_latent)';
z_sd  = z_all(1:n_e, pcs_used);
g_lo = grids(pcs_used, 1)'; g_hi = grids(pcs_used, end)';
outGrid = @(S) S < g_lo | S > g_hi;                            % fits x PCs used, in score units
e_out = outGrid(pc_score(1:n_e, pcs_used));
fprintf('\nExpert rats, PC scores in SD units (* = outside the grid):\n');
fprintf('%-11s %-3s%s\n', 'rat', '', sprintf('%9s', "PC" + pcs_used));
for r = 1 : height(e_info)
    s = '';
    for a = 1 : numel(pcs_used)
        if e_out(r,a), m = '*'; else, m = ' '; end
        s = [s sprintf('%8.2f%s', z_sd(r,a), m)]; %#ok<AGROW>
    end
    fprintf('%-11s %-3s%s\n', e_info.rat(r), cohort_names{e_info.cohort(r)}, s);
end
for q = 1 : n_pairs
    [~, aq] = ismember(pairs(q,:), pcs_used);
    in_q = ~any(e_out(:, aq), 2);
    fprintf('%s: %d/%d expert rats inside the grid (%s)\n', strjoin("PC" + pairs(q,:), ' x '), nnz(in_q), n_e, ...
        strjoin(compose('%s %d', string(cohort_names(:)), accumarray(e_info.cohort(in_q), 1, [numel(cohort_names) 1])), ', '));
end
% weekly fits (in the PCA or not), projected on the PCs used
w_sc = ((fit_params(:, pc_param_idx) - pc.mu) ./ pc.sd) * pc_coeff;
w_out = outGrid(w_sc(:, pcs_used));
fprintf('Weekly fits: %d/%d outside the grid on a PC used; max |score| %s SD\n', ...
    sum(any(w_out, 2)), size(w_sc, 1), mat2str(max(abs(w_sc(:, pcs_used) ./ sqrt(pc_latent(pcs_used))'), [], 1), 3));
expert = struct('params', e_all, 'info', e_info, 'pc_score_sd', z_all(1:n_e, :), 'dirs', {expert_dirs});
end

%% sessions and base simulation settings per environment

simParamSets = struct;
median_ref   = struct;
for e = 1 : numel(envs)
    env = envs{e};
    rng(env_seed, 'twister');
    [rprobset, is_unstr] = generateRProbSet(n_rounds, n_trials_per_block, n_arms, ...
        strcmp(env, 'unstr'), n_blocks_per_round, pure);

    sps = struct;
    sps.model      = simModel;
    sps.algo       = algo;
    sps.env        = env;
    sps.pure       = pure;
    sps.param_bnds = range_bnds;
    sps.param_names = param_names;
    sps.linear_env = 1;
    sps.n_rounds   = n_rounds;
    sps.n_trials_per_block = n_trials_per_block;
    sps.n_blocks_per_round = n_blocks_per_round;
    sps.n_trials   = n_trials_per_block * n_blocks_per_round;
    sps.rprobset   = rprobset;
    sps.is_unstr   = is_unstr;
    sps.env_seed   = env_seed;
    sps.sim_seed   = sim_seed;
    sps.use_parfor = false;      % one CPU per array task
    simParamSets.(env) = sps;

    % reference: the fixed param set on its own (median params; for the PC
    % designs the expert mean params, i.e. all PC scores 0). Kept under the
    % name median_ref for every design.
    fL = computeFitnessLandscape(sps, fixed);
    median_ref.(env).sess_reward   = single(fL.sess_reward);
    median_ref.(env).mean_reward   = fL.mean_reward;
    median_ref.(env).sem_reward    = fL.sem_reward;
    median_ref.(env).max_reward    = mean(fL.max_reward);
    median_ref.(env).chance_reward = mean(fL.chance_reward);
    if is_pc, ref_name = 'mean'; else, ref_name = 'median'; end
    fprintf('%-5s env: %s params reward %.3f +/- %.3f (max %.3f, chance %.3f); %d/%d unstructured sessions\n', ...
        env, ref_name, fL.mean_reward, fL.sem_reward, mean(fL.max_reward), mean(fL.chance_reward), sum(is_unstr), n_rounds);
end

%% timing test: simulate a few sets in serial and extrapolate (optional)

% n_test = 20;
% tic;
% computeFitnessLandscape(simParamSets.(envs{1}), repmat(fixed, n_test, 1));
% t_set = toc / n_test;
% fprintf('%.2f s/set -> ~%.0f min per task (%d sets), ~%.0f CPU-h for all %d envs\n', t_set, ...
%     t_set*n_grid^n_dim/n_chunks/60, n_grid^n_dim/n_chunks, t_set*n_pairs*n_grid^n_dim*numel(envs)/3600, numel(envs));

%% save setup and write the submit script

for e = 1 : numel(envs)
    mkdir(fullfile(runDir, envs{e}, 'chunks'));
    mkdir(fullfile(runDir, envs{e}, 'Jobs'));
end

save(fullfile(runDir, 'setup.mat'), 'simModel', 'param_names', 'free_params', 'model_bnds', ...
    'range_bnds', 'pct', 'rat_pct', 'range_mode', 'design', 'fixed', 'grids', 'pairs', 'n_grid', 'n_chunks', 'n_pairs', 'n_tasks', ...
    'envs', 'simParamSets', 'median_ref', 'weekly_dirs', 'cohort_names', 'cohort_rats', ...
    'fit_params', 'cohort', 'fits_used', 'fit_info', 'expert', 'pc');

fid = fopen(fullfile(runDir, 'submit_pairGrid.sh'), 'w');
fprintf(fid, '#!/bin/bash\n');
for e = 1 : numel(envs)
    fprintf(fid, 'sbatch -J %s_%s --array=1-%d%%%d %s %s %s\n', job_prefix, envs{e}, n_tasks, max_concurrent, ...
        submit_script, runFolder, envs{e});
end
fclose(fid);

fprintf('\nSaved %s\nTest first:   sbatch -J %s_test --array=1-2 %s %s %s\nThen submit:  bash %s\n', ...
    fullfile(runDir, 'setup.mat'), job_prefix, submit_script, runFolder, envs{1}, fullfile(runDir, 'submit_pairGrid.sh'));
