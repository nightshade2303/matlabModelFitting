function [recParams, simParams, rec_nll, rec_pR2, rec_aic, rec_bic, rec_info] = paramRecovery(simParamSet, fitParamSet, n_reps, rep_idx)
% rep_idx (optional): which reps to fit (default 1:n_reps); outputs have one row per
% entry. All n_reps reps are simulated first, then the rep_idx reps are fit.

if nargin < 4 || isempty(rep_idx)
    rep_idx = 1 : n_reps;
end
rep_idx = rep_idx(:)';
assert(all(rep_idx >= 1 & rep_idx <= n_reps & rep_idx == round(rep_idx)), ...
    'rep_idx must be integers in 1..%d', n_reps);
n_run = numel(rep_idx);

if ~isfield(fitParamSet,'linear_env')
    fitParamSet.linear_env = 1; % Set default value for linear_env if not provided
end

if ~isfield(simParamSet,'linear_env')
    simParamSet.linear_env = 1; % Set default value for linear_env if not provided
end

if ~isfield(fitParamSet,'rnd_flag')
    fitParamSet.rnd_flag = 0; % Set default value for rnd_flag if not provided
end

if ~isfield(fitParamSet,'crossval')
    fitParamSet.crossval = 'kfold'; % Set default value for crossval if not provided
end

if ~isfield(simParamSet,'logspace')
    simParamSet.logspace = zeros(size(simParamSet.param_bnds(1,:))); % Set default value for logspace if not provided
end

if ~isfield(simParamSet,'rnd_seed')
    simParamSet.rnd_seed = 1; % Set default value for rnd_seed if not provided
end

n_arms = size(simParamSet.rprobset, ndims(simParamSet.rprobset)); % arms are the last dim (2D: sets x arms; 3D blocked: rounds x trials x arms)
n_sim_params = size(simParamSet.param_bnds,2);
log_params = simParamSet.logspace == 1;


%% Sim loop

allSimParams = zeros(n_reps,n_sim_params);

rng(simParamSet.rnd_seed, 'twister');
rnd_nums = rand(n_reps,n_sim_params);

choices = zeros(simParamSet.n_rounds, simParamSet.n_trials, n_reps);
rewards = zeros(simParamSet.n_rounds, simParamSet.n_trials, n_reps);

% simulate choices and rewards over all reps (even if only some are fit below)
for rp = 1 : n_reps

    % Pick random params from uniform distribution within sim param bnds (either linear or log-spaced)
    % linear range
    if any(~log_params)
        allSimParams(rp,~log_params) = rnd_nums(rp,~log_params) ...
            .* (simParamSet.param_bnds(2,~log_params)-simParamSet.param_bnds(1,~log_params)) ...
            +  simParamSet.param_bnds(1,~log_params);
    end
    % log range
    if any(log_params)
        allSimParams(rp,log_params) = exp(rnd_nums(rp,log_params) ...
            .* log(simParamSet.param_bnds(2,log_params)./simParamSet.param_bnds(1,log_params)) ...
            +  log(simParamSet.param_bnds(1,log_params)));
    end

    % simulate choices and rewards
    [choices(:,:,rp), rewards(:,:,rp)] = simAlgosBlocked(simParamSet.algo, allSimParams(rp,:), simParamSet.n_rounds, simParamSet.n_trials_per_block, simParamSet.rprobset, simParamSet.linear_env, simParamSet.n_blocks_per_round);

end
disp ("Simulated data");

% keep only the reps to be fit
simParams = allSimParams(rep_idx,:);
choices = choices(:,:,rep_idx);
rewards = rewards(:,:,rep_idx);
%% Fitting loop

n_rec_params = size(fitParamSet.param_bnds,2);
recParams = zeros(n_run,n_rec_params);
rec_nll = zeros(n_run,1);
rec_pR2 = zeros(n_run,1);
rec_aic = zeros(n_run,1);
rec_bic = zeros(n_run,1);
rec_info = cell(n_run,1); % per-rep fit_info from fitModel (n_obs; fold-wise NLL/trials when cross-validating)

% fitting loop over reps (parallel across reps; runs serially if no pool / no Parallel Computing Toolbox)
% no rng seed here: fits continue from the rng state at the end of the simulation loop
% a single rep runs on the client (no pool auto-start on 1-CPU single-rep jobs)
if n_run == 1
    max_workers = 0;
else
    max_workers = Inf;
end
parfor (j = 1 : n_run, max_workers)
    rp = rep_idx(j);
    disp(['Fitting rep ' num2str(rp)]);
    [nll_rp, pR2_rp, params_rp, bic_rp, aic_rp, info_rp] = fitModel(fitParamSet, choices(:,:,j), rewards(:,:,j), n_arms);
    rec_info{j} = info_rp;
    rec_nll(j) = nll_rp;
    rec_pR2(j) = pR2_rp;
    recParams(j,:) = params_rp;
    if ~isempty(bic_rp) % fitModel returns [] for aic/bic when not computed
        rec_bic(j) = bic_rp;
        rec_aic(j) = aic_rp;
    end
end