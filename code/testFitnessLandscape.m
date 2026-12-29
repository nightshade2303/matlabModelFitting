% testFitnessLandscape.m
% Stage 1 of the fitness-landscape analysis: draw many parameter sets for one
% model, simulate each on the same set of sessions, and save every choice and
% reward to output/sim/. Run the sections in order.

%% paths

codedir = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/code/';
savedir = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/output/sim/';
fitroot = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/output/r_fits/';
addpath([codedir 'HelperFunctions/']);

%% settings

simModel = "Qdghl";

% environment
env       = 'str';  % 'unstr' (unstructured) or 'str' (structured)
if ~isempty(getenv('LANDSCAPE_ENV')) % set by rLandscape_submit.sh <env>
    env = getenv('LANDSCAPE_ENV');
end
pure      = false;    % false = environment as run in the task (see generateRProbSet)
n_arms    = 4;
n_rounds  = 100;      % sessions per parameter set
n_trials_per_block = 150;
n_blocks_per_round = 2;
env_seed  = 3;        % seed for generating the sessions

% parameter sets
n_sets     = 10000;
sampling   = 'rand';  % 'rand', 'sobol' or 'lhs'
param_seed = 1;       % seed for drawing parameter sets
sim_seed   = 2;       % seed for the simulations (same for every set)

% parameter bounds: 'model'     = full modelParamBounds range,
%                   'quartiles' = from the quartiles of the rats' fitted params
%                                 (non-parametric): per free param
%                                 lb = median - k*(median - Q1)
%                                 ub = median + k*(Q3 - median)
%                                 clipped to the model bounds. Params are
%                                 drawn uniformly in raw space (no transforms).
bnds_source = 'quartiles';
if ~isempty(getenv('LANDSCAPE_BNDS')) % set by rLandscape_submit.sh <env> <bounds>
    bnds_source = getenv('LANDSCAPE_BNDS');
end
fit_dirs = {[fitroot '20261114_allblock_unstr_rats/20261115_B_Qdghl/'], ... % ub rats
            [fitroot '20261114_allblock_str_rats/20261115_B_Qdghl/']};      % sb rats (pooled with ub)
cohort_names = {'ub', 'sb'};
fit_opts = struct;
fit_opts.max_nll_per_trial = log(n_arms); % exclude fits with nll <= 0 / NaN (nothing fit) or nll per trial >= this (chance)
bnd_opts = struct;
bnd_opts.k = 3;                   % range = median - k*(median-Q1) to median + k*(Q3-median)

simParamSet = struct;
simParamSet.model      = simModel;
simParamSet.env        = env;
simParamSet.pure       = pure;
simParamSet.linear_env = 1;
simParamSet.n_rounds   = n_rounds;
simParamSet.n_trials_per_block = n_trials_per_block;
simParamSet.n_blocks_per_round = n_blocks_per_round;
simParamSet.n_trials   = n_trials_per_block*n_blocks_per_round;
simParamSet.sampling   = sampling;
simParamSet.param_seed = param_seed;
simParamSet.sim_seed   = sim_seed;
simParamSet.env_seed   = env_seed;
simParamSet.use_parfor = true;

[simParamSet.algo, simParamSet.param_bnds, param_names, free_params] = modelParamBounds(char(simModel));
simParamSet.param_names = param_names;
free_params = find(free_params);
simParamSet.model_bnds   = simParamSet.param_bnds;
simParamSet.bnds_source  = bnds_source;

switch bnds_source
    case 'model'
        % keep modelParamBounds
    case 'quartiles'
        % free params: from the quartiles of the pooled rats' fits; fixed params unchanged
        [fit_params, cohort, fit_info] = loadFitParams(fit_dirs, fit_opts);
        bad = fit_info(fit_info.excluded, :);
        for k = 1 : height(bad)
            fprintf('excluded: %s (%s, %s): %s\n', bad.rat(k), cohort_names{bad.cohort(k)}, bad.file(k), bad.reason(k));
        end
        simParamSet.fit_info = fit_info;
        model_bnds = simParamSet.model_bnds;
        n_params = size(model_bnds, 2);

        bnds_info = struct;
        bnds_info.k       = bnd_opts.k;
        bnds_info.q1      = NaN(1, n_params);
        bnds_info.median  = NaN(1, n_params);
        bnds_info.q3      = NaN(1, n_params);
        bnds_info.raw_lb  = NaN(1, n_params);   % before clipping to the model bounds
        bnds_info.raw_ub  = NaN(1, n_params);
        bnds_info.clipped = false(2, n_params); % [lb; ub] clipped to the model bound
        for p = free_params
            q = quantile(fit_params(:,p), [0.25 0.5 0.75]);
            bnds_info.q1(p) = q(1); bnds_info.median(p) = q(2); bnds_info.q3(p) = q(3);
            bnds_info.raw_lb(p) = q(2) - bnd_opts.k * (q(2) - q(1));
            bnds_info.raw_ub(p) = q(2) + bnd_opts.k * (q(3) - q(2));
            lb = max(bnds_info.raw_lb(p), model_bnds(1,p));
            ub = min(bnds_info.raw_ub(p), model_bnds(2,p));
            bnds_info.clipped(:,p) = [lb > bnds_info.raw_lb(p); ub < bnds_info.raw_ub(p)];
            simParamSet.param_bnds(:,p) = [lb; ub];
        end
        simParamSet.param_transform = repmat("none", 1, n_params); % uniform draws in raw space

        simParamSet.fit_dirs     = fit_dirs;
        simParamSet.cohort_names = cohort_names;
        simParamSet.fit_params   = fit_params;
        simParamSet.cohort       = cohort;
        simParamSet.bnds_info    = bnds_info;

        fprintf(['Quartiles of %d rats (%s). Bounds = median - %g*(median-Q1) to median + %g*(Q3-median),\n' ...
            'clipped to the model bounds; params drawn uniformly in raw space.\n'], ...
            size(fit_params,1), strjoin(compose('%s %d', string(cohort_names(:)), histcounts(cohort, 0.5:1:numel(fit_dirs)+0.5)'), ', '), ...
            bnd_opts.k, bnd_opts.k);
        fprintf('  %-11s %8s %8s %8s   %-22s %-22s %s\n', 'param', 'Q1', 'median', 'Q3', 'unclipped range', 'model bounds', 'sim range');
        for p = free_params
            clip_note = '';
            if any(bnds_info.clipped(:,p)), clip_note = ' (clipped)'; end
            fprintf('  %-11s %8.3f %8.3f %8.3f   [%8.3f, %8.3f]   [%8.3f, %8.3f]   [%8.3f, %8.3f]%s\n', ...
                param_names(p), bnds_info.q1(p), bnds_info.median(p), bnds_info.q3(p), ...
                bnds_info.raw_lb(p), bnds_info.raw_ub(p), model_bnds(1,p), model_bnds(2,p), ...
                simParamSet.param_bnds(1,p), simParamSet.param_bnds(2,p), clip_note);
        end
        collapsed = free_params(simParamSet.param_bnds(1, free_params) >= simParamSet.param_bnds(2, free_params));
        if ~isempty(collapsed)
            warning('Bounds collapse to one value for: %s. These params will be fixed.', ...
                strjoin(param_names(collapsed), ', '));
        end

        % diagnostic plot per param: rats' fitted values (stacked by cohort),
        % quartiles and the simulation range (skipped in batch jobs: no display)
        if ~batchStartupOptionUsed
            h_fits = figure('Position', [100 100 1200 800]);
            tiledlayout('flow', 'TileSpacing', 'compact');
            for p = free_params
                nexttile; hold on;
                x = fit_params(:,p);
                edges = linspace(min([x; simParamSet.param_bnds(1,p)]), max([x; simParamSet.param_bnds(2,p)]), 21);
                if edges(1) == edges(end), edges = x(1) + [-0.5 0.5]; end % all rats at one value
                centers = (edges(1:end-1) + edges(2:end)) / 2;
                counts_by_cohort = zeros(numel(centers), numel(fit_dirs));
                for k = 1 : numel(fit_dirs)
                    counts_by_cohort(:, k) = histcounts(x(cohort == k), edges);
                end
                hb = bar(centers, counts_by_cohort, 1, 'stacked', 'FaceAlpha', 0.6);
                for k = 1 : numel(fit_dirs), hb(k).DisplayName = cohort_names{k}; end
                xline(bnds_info.median(p), 'k-', 'LineWidth', 1.5, 'DisplayName', 'median');
                xline([bnds_info.q1(p) bnds_info.q3(p)], 'k--', 'LineWidth', 1, 'DisplayName', 'Q1 / Q3');
                xline(simParamSet.param_bnds(:,p), 'r:', 'LineWidth', 1.5, 'DisplayName', 'sim range');
                xlabel(param_names(p)); ylabel('# rats');
            end
            lgd = legend;
            lgd.Layout.Tile = 'east'; % outside the panels
            sgtitle(sprintf('%s: %d rats; red dotted = median - %g(med-Q1) to median + %g(Q3-med)', ...
                simModel, size(fit_params,1), bnd_opts.k, bnd_opts.k));
        end
    otherwise
        error('bnds_source must be ''model'' or ''quartiles''');
end

% sessions: every parameter set is simulated on these same sessions
rng(env_seed, 'twister');
[simParamSet.rprobset, simParamSet.is_unstr] = generateRProbSet(n_rounds, ...
    n_trials_per_block, n_arms, strcmp(env, 'unstr'), n_blocks_per_round, pure);

%% timing test: simulate a few sets and extrapolate

% n_test = 20;
% testSet = simParamSet;
% testSet.use_parfor = false;
% tic;
% fL_test = computeFitnessLandscape(testSet, n_test);
% t_test = toc;
% fprintf('%d sets: %.1f s (%.2f s/set) -> ~%.1f CPU-min for %d sets\n', ...
%     n_test, t_test, t_test/n_test, t_test/n_test*n_sets/60, n_sets);

%% run and save

% Slurm jobs (rLandscape_submit.sh) set the folder name, so results go
% where the job's logs are; otherwise build it from today's date
savefolder = getenv('LANDSCAPE_SAVEFOLDER');
if isempty(savefolder)
    savefolder = sprintf('%s_landscape_%s', char(datetime("now","Format","yyyyMMdd")), env);
end
savepath = fullfile(savedir, savefolder);
if exist(savepath, 'dir') ~= 7
    mkdir(savepath);
end
savefile = fullfile(savepath, sprintf('%s_%s_n%d_%sbnds.mat', simModel, sampling, n_sets, bnds_source));
if exist(savefile, 'file') == 2
    error('%s already exists; change the settings or delete it first', savefile);
end

% under Slurm: start a pool sized to the allocation (otherwise parfor opens
% the default pool, which may use more cores than were allocated)
n_workers = str2double(getenv('SLURM_CPUS_PER_TASK'));
own_pool = false; % true if this script started the pool (then it also closes it)
if simParamSet.use_parfor && ~isnan(n_workers) && n_workers > 1 && isempty(gcp('nocreate'))
    pc = parcluster('Processes');
    % per-job storage dir so concurrent jobs don't clash in ~/.matlab
    job_storage = fullfile(tempdir, ['matlab_pool_' getenv('SLURM_JOB_ID')]);
    if ~exist(job_storage, 'dir'); mkdir(job_storage); end
    pc.JobStorageLocation = job_storage;
    pc.NumWorkers = n_workers;
    parpool(pc, n_workers);
    own_pool = true;
end

% simulate and save; the pool started above is shut down afterwards (also on
% error), so the workers exit cleanly before MATLAB and the Slurm job end
try
    tic;
    fL = computeFitnessLandscape(simParamSet, n_sets);
    fprintf('Simulated %d sets in %.1f min\n', n_sets, toc/60);

    save(savefile, 'fL', 'simParamSet', '-v7.3');
    fprintf('Saved %s\n', savefile);
    run_err = [];
catch run_err
end
if own_pool
    delete(gcp('nocreate'));
    if exist(job_storage, 'dir') == 7
        rmdir(job_storage, 's');
    end
    fprintf('Closed the parallel pool\n');
end
if ~isempty(run_err)
    rethrow(run_err);
end

%% quick look: top parameter sets vs all sets

% % load(savefile, 'fL', 'simParamSet'); % to start from a saved run
% top_pct = 1; % percent of best-performing sets to keep

% [~, order] = sort(fL.mean_reward, 'descend');
% n_top = max(1, round(fL.n_sets * top_pct/100));
% top_idx = order(1:n_top);

% fprintf('mean reward: best %.3f, top %g%% cutoff %.3f, median %.3f (max possible %.3f, chance %.3f)\n', ...
%     fL.mean_reward(order(1)), top_pct, fL.mean_reward(top_idx(end)), median(fL.mean_reward), ...
%     mean(fL.max_reward), mean(fL.chance_reward));
% fprintf('typical SEM of a set''s mean reward: %.4f\n', median(fL.sem_reward));

% h_rew = figure;
% histogram(fL.mean_reward, 100); hold on;
% xline(fL.mean_reward(top_idx(end)), 'r', sprintf('top %g%%', top_pct));
% xlabel('mean reward'); ylabel('# parameter sets'); title(simModel);

% h_par = figure;
% tiledlayout('flow', 'TileSpacing', 'compact');
% for p = free_params
%     nexttile;
%     edges = linspace(fL.param_bnds(1,p), fL.param_bnds(2,p), 21);
%     histogram(fL.simParams(:,p), edges, 'Normalization', 'pdf'); hold on;
%     histogram(fL.simParams(top_idx,p), edges, 'Normalization', 'pdf');
%     xlabel(param_names(p));
% end
% legend({'all', sprintf('top %g%%', top_pct)});
% sgtitle(sprintf('%s: params of top %g%% vs all sets', simModel, top_pct));

% % in batch jobs (Slurm) nobody sees the figures, so save them next to the results
% if batchStartupOptionUsed
%     [~, fname] = fileparts(savefile);
%     exportgraphics(h_rew, fullfile(savepath, [fname '_reward.png']));
%     exportgraphics(h_par, fullfile(savepath, sprintf('%s_top%gpct_params.png', fname, top_pct)));
% end
