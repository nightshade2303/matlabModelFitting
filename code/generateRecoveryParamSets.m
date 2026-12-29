% generateRecoveryParamSets.m
% Writes every parameter / model recovery folder (sim-X_fit-Y_<n_rounds>.mat inputs,
% Jobs/, submit scripts) for the run specs below, in both environments.
%
% Simulated parameters are drawn uniformly within modelParamBounds, and fits use the
% same bounds (hard and plausible). Note: rat fits (generateRatFitParams.m) cap the
% plausible upper bound of beta at 20.
%
% Submit scripts in output/r_recovery/, to be run in this order:
%   <date>_submit_1_main.sh   all pairs except those below
%   <date>_submit_2_Gduhl.sh  fits of splitFitModels (one array task per rep)
%   <date>_submit_3_Ighl.sh   every pair that simulates or fits a deferModels model

%% Paths

savedir = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/output/r_recovery/';
addpath('./HelperFunctions/');

%% Settings

run_date = char(datetime("now","Format","yyyyMMdd"));
envs = ["str", "unstr"]; % structured, unstructured

% fit models too slow for one job of n_reps: one array task per rep (rParamRecRep_submit.sh),
% then combine with mergeParamRecReps
splitFitModels = "Gduhl";
% models whose pairs get their own submit script, to run later
deferModels = "Ighl";

Qseries = ["Q", "Qd", "Qdh", "Qdhl", "Qdghl"];
compare = ["Qdghl", "Bduhl", "Gduhl", "Ighl"];

% paramRecOnly: true  = param recovery only (fit each sim model with itself)
%               false = model recovery (fit each sim model with every model)
% One folder per row and env: <date>_modelRec_<n_rounds><folder tag>_<env>
%   n_rounds  folder tag  models   paramRecOnly
runSpecs = { ...
      5,      '_Q',       "Qdghl", true; ...
     10,      '_Q',       "Qdghl", true; ...
     20,      '_Q',       "Qdghl", true; ...
    100,      '_Q',       "Qdghl", true; ...
     50,      '_Q',       Qseries, false; ...
     50,      '',         compare, false};

n_reps = 100;
n_blocks_per_sess = 2;
n_trials_per_block = 150;

% Sim param set
mySimParamSet = struct;
mySimParamSet.rnd_seed = 1;
mySimParamSet.linear_env = 1;
% need all of the following for paramrec
mySimParamSet.n_trials = n_blocks_per_sess*n_trials_per_block;
mySimParamSet.n_trials_per_block = n_trials_per_block;
mySimParamSet.n_blocks_per_round = n_blocks_per_sess;

% Fit params set
myFitParamSet = struct;
myFitParamSet.crossval = 'none';
myFitParamSet.optim = 'bads';
myFitParamSet.kfolds = 1;
myFitParamSet.iters = 5;
myFitParamSet.linear_env = 1;
myFitParamSet.rnd_flag = 0;

% submit stages: script name in each folder, and name of the script that runs them all
stageFiles = {'submit_jobs_rec.sh', 'submit_jobs_rec_Gduhl.sh', 'submit_jobs_rec_Ighl.sh'};
stageAll   = strcat(run_date, {'_submit_1_main.sh', '_submit_2_Gduhl.sh', '_submit_3_Ighl.sh'});

%% Stop before writing anything if a folder is already in use

folderName = @(s, env) sprintf('%s_modelRec_%d%s_%s', run_date, runSpecs{s,1}, runSpecs{s,2}, env);
for s = 1 : size(runSpecs, 1)
    for env = envs
        savepath = [savedir, folderName(s, env)];
        if exist(savepath, 'dir') == 7 && numel(dir(savepath)) > 2
            error('%s is not empty', savepath);
        end
    end
end

%% Write the folders

stageScripts = cell(1, numel(stageFiles)); % per stage: folder scripts to run
mergeFolders = {};                         % folders with per-rep fits to merge

for s = 1 : size(runSpecs, 1)
    [n_rounds, ~, modelList, paramRecOnly] = runSpecs{s, :};

    for env = envs
        savefolder = folderName(s, env);
        savepath = [savedir, savefolder, '/'];
        mkdir([savepath 'Jobs']);

        % seeded environment with exactly n_rounds sessions: every sim and fit model
        % (and every rerun) gets the identical reward schedule
        rng(mySimParamSet.rnd_seed, 'twister');
        rprobset = generateRProbSet(n_rounds, n_trials_per_block, 4, env == "unstr", n_blocks_per_sess);

        cmds = cell(1, numel(stageFiles)); % sbatch commands per stage

        for simModel = modelList
            simParamSet = mySimParamSet; % Copy simulation parameters
            simParamSet.n_rounds = n_rounds;
            simParamSet.rprobset = rprobset;
            simParamSet.model = simModel;
            [simParamSet.algo, simParamSet.param_bnds] = modelParamBounds(char(simModel));

            if paramRecOnly
                fitModels = simModel;
            else
                fitModels = modelList;
            end

            for recModel = fitModels
                fitParamSet = myFitParamSet; % Copy fit parameters
                fitParamSet.model = recModel;
                [fitParamSet.algo, fit_param_bnds] = modelParamBounds(char(recModel));
                fitParamSet.param_bnds = [fit_param_bnds; fit_param_bnds; mean(fit_param_bnds,1)];

                recName = sprintf('sim-%s_fit-%s', simModel, recModel);
                save(sprintf('%s%s_%d.mat', savepath, recName, n_rounds), 'simParamSet', 'fitParamSet', 'n_reps');

                % format sbatch command
                is_split = ismember(recModel, splitFitModels);
                if is_split
                    cmd = sprintf('sbatch -J %s_%s_%d -t 2-00:00 --array=1-%d ../../rParamRecRep_submit.sh %s %s_%d', ...
                        simModel, recModel, n_rounds, n_reps, savefolder, recName, n_rounds);
                else
                    cmd = sprintf('sbatch -J %s_%s -t 3-00:00 --array=%d ../../rParamRec_submit.sh %s %s', ...
                        simModel, recModel, n_rounds, savefolder, recName);
                end

                if any(ismember([simModel, recModel], deferModels))
                    stage = 3;
                elseif is_split
                    stage = 2;
                else
                    stage = 1;
                end
                cmds{stage}{end+1} = cmd;
            end
        end

        % submit scripts for this folder
        for stage = find(~cellfun(@isempty, cmds))
            script = [savepath stageFiles{stage}];
            writeScript(script, [{sprintf('cd %sJobs/ || exit 1', savepath)}, cmds{stage}]);
            stageScripts{stage}{end+1} = ['bash ' script];
        end
        if any(ismember(modelList, splitFitModels))
            mergeFolders{end+1} = savepath(1:end-1); %#ok<SAGROW>
        end
        fprintf('%s: %d main, %d per-rep, %d deferred sbatch commands\n', savefolder, cellfun(@numel, cmds));
    end
end

%% Scripts that submit each stage over all folders

fprintf('\nSubmit in this order, each after the previous one has finished:\n');
for stage = 1 : numel(stageFiles)
    writeScript([savedir stageAll{stage}], stageScripts{stage});
    fprintf('  bash %s%s\n', savedir, stageAll{stage});
end
fprintf('When per-rep tasks finish, combine them with:\n');
fprintf('  mergeParamRecReps(''%s'')\n', mergeFolders{:});

function writeScript(fname, lines)
fid = fopen(fname, 'w');
assert(fid > 0, 'could not write %s', fname);
fprintf(fid, '#!/bin/bash\n');
fprintf(fid, '%s\n', lines{:});
fclose(fid);
end
