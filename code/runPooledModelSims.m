function outFile = runPooledModelSims(dataDir, fitBase, outDir, modelIdx, n_sim_rep)
% RUNPOOLEDMODELSIMS  Simulate one model of modelList on the pooled expert rats
% (ub + sb) and save the block-aligned per-rat curves of data and simulation.
% This is the heavy part of the "compare all models" cells of pooledSimulation.m,
% made to run on the SLURM server (rPooledSim_submit.sh: one array task per model).
% Plot the saved files with plotPooledModels.m.
%
%   dataDir   folder with rMABpre_20261113.mat and rMABstr_20261113.mat
%   fitBase   folder holding the 20261114_allblock_{unstr,str}_rats fit folders
%   outDir    where models_<model>.mat is written (created if missing)
%   modelIdx  index into modelList below
%   n_sim_rep times each session's reward schedule is simulated (default 100);
%             use a small value for a quick local test
%
% Rats and sessions are chosen as in pooledSimulation.m: expertRats, expertSessions
% (trials 1:300), and only rats with a compModel fit. Each model is simulated with
% rng(1, 'twister') and the rats in order, so the result matches the script.

if nargin < 5
    n_sim_rep = 100;
end

code_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(code_dir, 'HelperFunctions'));
helper_dir = fullfile(code_dir, 'pooledSimHelpers');   % server only: helpers missing from its HelperFunctions
if isfolder(helper_dir)
    addpath(helper_dir);
end
maxNumCompThreads(1);   % one core per SLURM task

% settings, as in pooledSimulation.m
metric = "bic";
datapath = ["20261114_allblock_unstr_rats", "20261114_allblock_str_rats"];
datatype = ["ub", "sb"];
data_files = ["rMABpre_20261113.mat", "rMABstr_20261113.mat"];   % per datatype; both hold the variable rMABpre
modelList = ["Q", "Qd", "Qdh", "Qdhl", "Qdghl"];
compModel = "Qdghl";   % rats without a fit of this model are left out, as in the script
trials = 1:300;
sess_len = 100;
end_len = 25;   % trials shown from the end of block 1
seg_lens = [sess_len, end_len, sess_len];   % block 1 start, block 1 end, block 2 start
pool_name = strjoin(datatype, '+');

model = modelList(modelIdx);
fprintf('runPooledModelSims: %s (%d of %d), n_sim_rep = %d\n', model, modelIdx, numel(modelList), n_sim_rep);
t0 = tic;

% fits: datapath folders are joined to fitBase with a trailing separator
fitBase = char(fitBase);
if ~endsWith(fitBase, {'/', '\'})
    fitBase = [fitBase, filesep];
end
bigStruct = readRatFits(metric, fitBase, datapath + filesep, datatype, modelList);

% pooled data: every rat in its own environment
pooled_data = struct('ratName', {}, 'choices', {}, 'rewards', {}, 'rew_probs', {}, ...
    'blocks', {}, 'env', {}, 'subj', {});
for d = 1:numel(datatype)
    fitData = datatype(d);
    S = load(fullfile(dataDir, data_files(d)), 'rMABpre');
    rMABpre = S.rMABpre;
    ms = bigStruct(d).model_struct;
    subj = ms(1).subjIndex;
    params = ms([ms.model] == compModel).params;
    for id = 1:length(subj)
        rd = rMABpre(subj(id));
        if ~ismember(rd.ratName, expertRats(fitData))
            continue
        end
        sess_idx = expertSessions(rd, trials);
        if isempty(sess_idx) || any(isnan(params(id, :)))
            continue
        end
        pooled_data(end+1) = struct('ratName', rd.ratName, ...
            'choices', rd.choices(sess_idx, trials), ...
            'rewards', rd.rewards(sess_idx, trials), ...
            'rew_probs', rd.rewardprobs(sess_idx, trials, :), ...
            'blocks', rd.blockIDs(sess_idx, trials), ...
            'env', fitData, ...
            'subj', subj(id)); %#ok<AGROW>
    end
end
fprintf('%d rats (%s), data loaded after %.0f s\n', numel(pooled_data), pool_name, toc(t0));

% data curves
[datR, datS, datD] = blockMeasures(pooled_data, 'choices', 'rewards', 'blocks', seg_lens);

% simulate this model: each rat with its fitted params, each session n_sim_rep times
algo = modelParamBounds(model);
rng(1, 'twister');
sim_str = pooled_data;
[sim_str.simchoices, sim_str.simrewards, sim_str.simblocks] = deal([]);
for rat = 1:numel(sim_str)
    env = find(datatype == sim_str(rat).env);
    ms = bigStruct(env).model_struct([bigStruct(env).model_struct.model] == model);
    p = ms.params(ms.subjIndex == sim_str(rat).subj, :);
    rps = repmat(sim_str(rat).rew_probs, n_sim_rep, 1, 1);
    sim_str(rat).simblocks = repmat(sim_str(rat).blocks, n_sim_rep, 1);
    if isempty(p) || any(isnan(p))
        warning('%s: no fit for %s, skipping rat', model, sim_str(rat).ratName);
        sim_str(rat).simchoices = NaN(size(sim_str(rat).simblocks));
        sim_str(rat).simrewards = NaN(size(sim_str(rat).simblocks));
        continue
    end
    [sim_str(rat).simchoices, sim_str(rat).simrewards] = simAlgosBlocked(algo, p(1, :), ...
        size(rps, 1), length(trials), rps.*0.01, 1);
    fprintf('  rat %d/%d (%s) done after %.0f s\n', rat, numel(sim_str), sim_str(rat).ratName, toc(t0));
end
[simR, simS, simD] = blockMeasures(sim_str, 'simchoices', 'simrewards', 'simblocks', seg_lens);

% save
if ~isfolder(outDir)
    mkdir(outDir);
end
ratNames = string({pooled_data.ratName});
envs = [pooled_data.env];
outFile = fullfile(outDir, "models_" + model + ".mat");
save(outFile, 'model', 'modelIdx', 'modelList', 'simR', 'simS', 'simD', 'datR', 'datS', 'datD', ...
    'seg_lens', 'pool_name', 'n_sim_rep', 'ratNames', 'envs', 'datatype', 'datapath', 'metric');
fprintf('saved %s after %.0f s\n', outFile, toc(t0));
end
