function [recParams, simParams, rec_nll, rec_pR2] = paramRecoveryRCwrapper(simRecPath, rep)
%paramRecoveryRCwrapper load sim and params file and save fits
%
%   paramRecoveryRCwrapper(simRecPath)       all n_reps reps, saves <simRecPath>_result.mat
%   paramRecoveryRCwrapper(simRecPath, rep)  one rep only (one Slurm array task),
%                                            saves <simRecPath>_result_<rep>.mat;
%                                            combine with mergeParamRecReps(simRecPath)

addpath('./HelperFunctions/');

if nargin < 2
    rep = [];
end
if ischar(rep) || isstring(rep)
    rep = str2double(rep);
end

% load sim and fitParamSets
load([simRecPath '.mat'], 'simParamSet','fitParamSet','n_reps');

% single-rep mode: skip if this rep is already done
if ~isempty(rep)
    outfile = sprintf('%s_result_%d.mat', simRecPath, rep);
    if exist(outfile, 'file') == 2
        fprintf('%s exists, skipping\n', outfile);
        recParams = []; simParams = []; rec_nll = []; rec_pR2 = [];
        return;
    end
end

switch fitParamSet.optim
    case 'bads'
        addpath(genpath('./bads-master/'));
    case 'fmin'
        addpath('./fminsearchbnd/');
end

% start a local parallel pool sized to the Slurm allocation (after addpath so workers inherit the path)
% (not in single-rep mode: one rep runs serially)
n_workers = str2double(getenv('SLURM_CPUS_PER_TASK'));
if isnan(n_workers) || n_workers < 1
    n_workers = feature('numcores');
end
if isempty(rep) && isempty(gcp('nocreate')) && n_workers > 1
    pc = parcluster('Processes');
    % per-job storage dir so concurrent array tasks don't clash in ~/.matlab
    job_storage = fullfile(tempdir, ['matlab_pool_' getenv('SLURM_JOB_ID') '_' getenv('SLURM_ARRAY_TASK_ID')]);
    if ~exist(job_storage, 'dir'); mkdir(job_storage); end
    pc.JobStorageLocation = job_storage;
    pc.NumWorkers = n_workers;
    parpool(pc, n_workers);
end

tic;
% rec_nll is the in-sample NLL (crossval 'none') or the summed held-out NLL (crossval);
% rec_info{rep} holds n_obs and, when cross-validating, fold-wise NLL / trial counts / params
if isempty(rep)
    [recParams, simParams, rec_nll, rec_pR2, rec_aic, rec_bic, rec_info] = paramRecovery(simParamSet, fitParamSet, n_reps);
    % save fit results to disk
    save([simRecPath '_result.mat'],'recParams','simParams','rec_nll','rec_pR2','rec_aic','rec_bic','rec_info','n_reps');
else
    [recParams, simParams, rec_nll, rec_pR2, rec_aic, rec_bic, rec_info] = paramRecovery(simParamSet, fitParamSet, n_reps, rep);
    % write to a temp file and rename, so an interrupted job never leaves a complete-looking file
    tmpfile = sprintf('%s_result_%d.tmp.mat', simRecPath, rep);
    save(tmpfile,'recParams','simParams','rec_nll','rec_pR2','rec_aic','rec_bic','rec_info','n_reps','rep');
    movefile(tmpfile, outfile);
end
disp('Param recovery completed.');
toc;
end
