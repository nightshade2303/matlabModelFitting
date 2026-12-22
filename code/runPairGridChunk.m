function runPairGridChunk(runDir, env, taskID)
%RUNPAIRGRIDCHUNK  Simulate one strip of one pair's parameter grid (one Slurm array task).
%
%   runPairGridChunk(runDir, env, taskID)
%
% Inputs
%   runDir  run folder made by setupPairGrid.m (holds setup.mat)
%   env     'unstr' or 'str' (a field of simParamSets in setup.mat)
%   taskID  1 .. n_pairs*n_chunks. pair = ceil(taskID/n_chunks),
%           chunk = mod(taskID-1, n_chunks)+1. The chunk covers rows
%           (chunk-1)*n_rows+1 : chunk*n_rows of the pair's first param
%           (n_rows = n_grid/n_chunks) x all n_grid values of the second.
%           The other params stay at their pooled-median values.
%
% Saves <runDir>/<env>/chunks/pairPP_chunkCC.mat with
%   sess_reward  n_sets x n_rounds single, mean reward in each session
%   simParams    n_sets x n_params parameter sets (one per row)
%   grid_idx     n_sets x 2 grid index of [first, second] param of the pair
%                (n_sets x 1 for design 'single', where pairs has one column;
%                n_sets x 3 for design 'pc3', where a chunk is a contiguous
%                block of n_grid^3/n_chunks linear indices of the cube)
%   pair, chunk, env, param_idx (the pair's two param indices)
%   PC designs ('pc', 'pcpair'; setup.mat has pc): param_idx are PC
%   indices, the sets come from pcScoresToParams, and the file also has
%   pc_scores  n_sets x n_dim scores of the PCs varied
%   clipped    n_sets x 1 true where a param was clipped to the model bounds
% Choices and trial-level rewards are not saved.
% Skips the work if the file already exists; writes to a .tmp.mat file first
% and renames it, so an interrupted job never leaves a complete-looking file.

addpath(fullfile(fileparts(mfilename('fullpath')), 'HelperFunctions'));
if ischar(taskID) || isstring(taskID), taskID = str2double(taskID); end

S = load(fullfile(runDir, 'setup.mat'), 'pairs', 'grids', 'fixed', 'n_grid', 'n_chunks', ...
    'n_tasks', 'simParamSets', 'model_bnds');
% PC designs: pc holds the PC space (older runs have no pc)
V = load(fullfile(runDir, 'setup.mat'), '-regexp', '^pc$');
is_pc = isfield(V, 'pc') && ~isempty(V.pc);
assert(isfield(S.simParamSets, env), 'unknown env ''%s''', env);
assert(taskID >= 1 && taskID <= S.n_tasks && taskID == round(taskID), ...
    'taskID must be an integer in 1..%d', S.n_tasks);

pair  = ceil(taskID / S.n_chunks);
chunk = mod(taskID - 1, S.n_chunks) + 1;
outdir  = fullfile(runDir, env, 'chunks');
outname = sprintf('pair%02d_chunk%02d', pair, chunk);
outfile = fullfile(outdir, [outname '.mat']);
if exist(outfile, 'file') == 2
    fprintf('%s exists, skipping\n', outfile);
    return;
end

% parameter sets of this strip
param_idx = S.pairs(pair, :);
if numel(param_idx) == 3
    % 3D cube ('pc3'): a contiguous block of linear indices, first dim fastest
    n_per = S.n_grid^3 / S.n_chunks;
    lin = (chunk-1)*n_per + (1:n_per);
    [i1, i2, i3] = ind2sub([S.n_grid S.n_grid S.n_grid], lin(:));
    grid_idx = [i1, i2, i3];
else
    % 1D / 2D: a strip of n_rows values of the first dim (x all of the second)
    n_rows = S.n_grid / S.n_chunks;
    ia = (chunk-1)*n_rows + (1:n_rows);
    if numel(param_idx) == 2
        [IA, IB] = ndgrid(ia, 1:S.n_grid);
        grid_idx = [IA(:), IB(:)];
    else                                % 1D sweep: one param only
        grid_idx = ia(:);
    end
end
if is_pc
    % param_idx are PC indices: scores on the grid for these PCs, 0 for the
    % rest, mapped back to params (clipped to the model bounds)
    sc = zeros(size(grid_idx, 1), size(V.pc.coeff, 2));
    for d = 1 : numel(param_idx)
        sc(:, param_idx(d)) = S.grids(param_idx(d), grid_idx(:,d))';
    end
    [simParams, clipped] = pcScoresToParams(sc, V.pc, S.fixed, S.model_bnds);
    pc_scores = sc(:, param_idx);
    fprintf('%d/%d sets clipped to the model bounds\n', nnz(clipped), numel(clipped));
else
    simParams = repmat(S.fixed, size(grid_idx, 1), 1);
    for d = 1 : numel(param_idx)
        simParams(:, param_idx(d)) = S.grids(param_idx(d), grid_idx(:,d))';
    end
end

simParamSet = S.simParamSets.(env);
simParamSet.use_parfor = false;
if is_pc, idx_name = 'PCs'; else, idx_name = 'params'; end
fprintf('task %d: env %s, pair %d (%s %s), chunk %d, %d sets\n', ...
    taskID, env, pair, idx_name, mat2str(param_idx), chunk, size(simParams, 1));

tic;
fL = computeFitnessLandscape(simParamSet, simParams);
sess_reward = single(fL.sess_reward);
clear fL;
fprintf('simulated in %.1f min\n', toc/60);

tmpfile = fullfile(outdir, [outname '.tmp.mat']);
if is_pc
    save(tmpfile, 'sess_reward', 'simParams', 'grid_idx', 'pair', 'chunk', 'env', 'param_idx', ...
        'pc_scores', 'clipped');
else
    save(tmpfile, 'sess_reward', 'simParams', 'grid_idx', 'pair', 'chunk', 'env', 'param_idx');
end
movefile(tmpfile, outfile);
fprintf('saved %s\n', outfile);

end
