function S = mergePairGrid(runDir, env)
%MERGEPAIRGRID  Collect the chunk files of one environment into reward grids.
%
%   S = mergePairGrid(runDir, env)
%
% Reads <runDir>/<env>/chunks/pairPP_chunkCC.mat (from runPairGridChunk) and
% saves <runDir>/pairGrid_<env>_summary.mat with struct S:
%   mean_reward  n_pairs x n_grid x n_grid, mean over sessions of the session reward
%   sem_reward   n_pairs x n_grid x n_grid, SEM over sessions
%                (dims 2 and 3 index the grids of pairs(:,1) and pairs(:,2))
%                For design 'single' both are n_params x n_grid (row k = param pairs(k)).
%                For design 'pc3' both are n_triples x n_grid x n_grid x n_grid
%                (dims 2-4 index the grids of pairs(:,1), pairs(:,2), pairs(:,3)).
%   design, range_mode  copied from setup.mat ('pair'/'pct' for older runs)
%   pairs, grids, fixed, param_names, free_params, pct, range_bnds
%   median_ref   reward of the median param set alone in this env
%   max_reward, chance_reward  expected reward of always picking the best arm /
%                picking at random, averaged over sessions
%   missing_tasks  task IDs with no (or unreadable) chunk file
%   PC designs ('pc', 'pcpair', 'pc3'; saved as pcSweep_<env>_summary.mat /
%   pcGrid_<env>_summary.mat / pcGrid3_<env>_summary.mat): pairs and grids index PCs, plus
%   pc           PC space from setup.mat (coeff, mu, sd, latent, rat scores, ...)
%   clipped      same size as mean_reward, 1 where a param was clipped
% Per-session rewards stay in the chunk files. Missing cells are NaN; the
% resubmit command for the missing tasks is printed.

addpath(fullfile(fileparts(mfilename('fullpath')), 'HelperFunctions'));
T = load(fullfile(runDir, 'setup.mat'), 'pairs', 'grids', 'fixed', 'param_names', ...
    'free_params', 'pct', 'range_bnds', 'n_grid', 'n_chunks', 'n_pairs', 'n_tasks', ...
    'simParamSets', 'median_ref');
% design / range_mode: older runs (before these settings existed) were 'pair' / 'pct'
V = load(fullfile(runDir, 'setup.mat'), '-regexp', '^(design|range_mode|pc)$');
if isfield(V, 'design'),     design = V.design;         else, design = 'pair'; end
if isfield(V, 'range_mode'), range_mode = V.range_mode; else, range_mode = 'pct'; end
is_pc = isfield(V, 'pc') && ~isempty(V.pc);
n_grid = T.n_grid;
n_dim  = size(T.pairs, 2);                                     % 3 = cube, 2 = pair grid, 1 = 1D sweep
n_exp  = n_grid^n_dim / T.n_chunks;                            % sets per chunk
[run_tag, job_prefix] = gridRunTag(design);
grid_sz = repmat(n_grid, 1, n_dim);

mean_reward = NaN([T.n_pairs, grid_sz], 'single');
sem_reward  = NaN([T.n_pairs, grid_sz], 'single');
clipped     = NaN([T.n_pairs, grid_sz], 'single');            % PC designs: 1 = a param was clipped
missing = [];
for id = 1 : T.n_tasks
    pair  = ceil(id / T.n_chunks);
    chunk = mod(id - 1, T.n_chunks) + 1;
    f = fullfile(runDir, env, 'chunks', sprintf('pair%02d_chunk%02d.mat', pair, chunk));
    if exist(f, 'file') ~= 2
        missing(end+1) = id; %#ok<AGROW>
        continue;
    end
    try
        if is_pc
            C = load(f, 'sess_reward', 'grid_idx', 'clipped');
        else
            C = load(f, 'sess_reward', 'grid_idx');
        end
        assert(size(C.sess_reward, 1) == n_exp && isequal(size(C.grid_idx), [n_exp n_dim]));
    catch err
        warning('could not read %s (%s)', f, err.message);
        missing(end+1) = id; %#ok<AGROW>
        continue;
    end
    m_c = mean(C.sess_reward, 2);
    s_c = std(C.sess_reward, 0, 2) / sqrt(size(C.sess_reward, 2));
    if n_dim == 1
        mean_reward(pair, C.grid_idx) = m_c;
        sem_reward(pair, C.grid_idx)  = s_c;
        if is_pc, clipped(pair, C.grid_idx) = C.clipped; end
    else
        % 2D or 3D: linear index within the pair's grid, then index into
        % the pair's slab (pair is dim 1 of the arrays)
        sub = num2cell(C.grid_idx, 1);
        lin = sub2ind(grid_sz, sub{:});
        flat = (lin - 1) * T.n_pairs + pair;
        mean_reward(flat) = m_c;
        sem_reward(flat)  = s_c;
        if is_pc, clipped(flat) = C.clipped; end
    end
end

rprobset = T.simParamSets.(env).rprobset;
S = struct;
S.env           = env;
S.design        = design;
S.range_mode    = range_mode;
S.mean_reward   = mean_reward;
S.sem_reward    = sem_reward;
S.pairs         = T.pairs;
S.grids         = T.grids;
S.fixed         = T.fixed;
S.param_names   = T.param_names;
S.free_params   = T.free_params;
S.pct           = T.pct;
S.range_bnds    = T.range_bnds;
S.median_ref    = T.median_ref.(env);
S.max_reward    = mean(mean(max(rprobset, [], 3), 2));
S.chance_reward = mean(mean(mean(rprobset, 3), 2));
S.missing_tasks = missing;
if is_pc
    S.pc      = V.pc;      % PC space; pairs / grids index PCs, not params
    S.clipped = clipped;
end

% summary file: pairGrid_<env> for the raw-param designs (as before),
% pcSweep_<env> / pcGrid_<env> for the PC designs
if is_pc, sum_tag = run_tag; else, sum_tag = 'pairGrid'; end
sum_file = fullfile(runDir, sprintf('%s_%s_summary.mat', sum_tag, env));
save(sum_file, 'S');
fprintf('%s: %d/%d tasks merged, saved %s\n', env, T.n_tasks - numel(missing), T.n_tasks, sum_file);
if ~isempty(missing)
    [~, runFolder] = fileparts(strip(runDir, 'right', filesep));
    fprintf('missing tasks: %s\nresubmit with:\n  sbatch -J %s_%s --array=%s %s %s %s\n', ...
        idsToRanges(missing), job_prefix, env, idsToRanges(missing), ...
        fullfile(fileparts(mfilename('fullpath')), 'rPairGrid_submit.sh'), runFolder, env);
end

end

function s = idsToRanges(ids)
% [1 2 3 7 9 10] -> '1-3,7,9-10'
ids = sort(ids(:))';
starts = ids([true, diff(ids) > 1]);
ends   = ids([diff(ids) > 1, true]);
parts = arrayfun(@(a, b) sprintf('%d-%d', a, b), starts, ends, 'UniformOutput', false);
single_id = starts == ends;
parts(single_id) = arrayfun(@num2str, starts(single_id), 'UniformOutput', false);
s = strjoin(parts, ',');
end
