% generateRatFitParams.m
% Writes the fit folders (rFitParams.mat, Jobs/, copy of the submit script) for
% every run set in the table below, and prints the sbatch commands.
%
% Run sets (each for allblock unstr and str rats):
%   Q expert    all sessions after day 30, one fit per rat
%   Q weekly    all sessions of each training week (weeks 1-8), one fit per week
%   comparison  expert sessions, at most 100 per rat (random, fixed seed), so
%               that Bduhl / Qdghl / Gduhl / Ighl are fit to the same data

%% Paths

basedir    = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/';
datadir    = [basedir 'data/'];
fitroot    = [basedir 'output/r_fits/'];
slurm_file = [basedir 'code/rMAB_submit.sh'];
addpath([basedir 'code/HelperFunctions/']);

%% Find subj/sess list
blocked_rats = {'Bidoof', 'Emolga', ...
    'Giratina', 'Ivysaur', 'Jigglypuff', 'Lugia',...
    'Quaxly', 'Sableye', 'Torchic',...
    'Uxie', 'Vanillish', 'Whismur',...
    'Yamper', 'Zorua'}; 

weekly_unstr_rats = {'Ivysaur', 'Jigglypuff', 'Lugia',...
    'Quaxly', 'Sableye', 'Torchic',...
    'Uxie', 'Vanillish', 'Whismur',...
    'Yamper', 'Zorua'};

unblocked_rats = {'test05022023', 'Blissey', 'Chikorita', 'Darkrai',...
    'Eevee', 'Goldeen', 'Hoppip', 'Inkay',...
    'Jirachi', 'Kirlia', 'Mesprit', 'Nidorina',...
    'Oddish', 'Quilava', 'Raltz'...
    'Shinx', 'Umbreon', ...
    'Wartortle',  ...
    'Cresselia', 'Haxorus'};

str_rats = {'HSB_F_006','HSB_F_007','HSB_F_008',...
    'HSB_F_009', 'HSB_F_010','HSB_F_011',...
    'HSB_F_012', 'HSB_F_013', 'HSB_F_014'};

weekly_str_rats = {'HSB_F_006','HSB_F_007','HSB_F_008',...
    'HSB_F_009', 'HSB_F_010',...
    'HSB_F_012', 'HSB_F_014'};

% dls_ub_rats = {'Torchic', 'Uxie', 'Vanillish', 'Yamper', 'Zorua'};
% dls_uu_rats = {'Blissey', 'Darkrai', 'Inkay', 'Mesprit', 'Quilava', 'Raltz', 'Zacian', 'Alakazam'};
dls_rats = {'Uxie', 'Vanillish',...
    'Zorua', 'Blissey', 'Darkrai',...
    'Inkay', 'Mesprit', 'Quilava', 'Raltz'};
% currently no Zacian, Yamper, Torchic

dms_rats = {'Giratina', 'Hoppip', 'Ivysaur',...
    'Kirlia', 'Lugia', 'Nidorina', 'Quaxly',...
    'Togepi', 'Whismur'};
% currently no Yanma

sham_rats = {'Emolga','Goldeen','Haxorus',...
    'Jigglypuff','Jirachi','Phione',...
    'Umbreon','test05022023'};
% currently no Vulpix

test_rat = {'Onix'};

%% Run sets

data_ub = 'rMABpre_20261113.mat';
data_sb = 'rMABstr_20261113.mat';
Qseries = ["Q", "Qd", "Qdh", "Qdhl", "Qdghl"];
compare = ["Gduhl", "Bduhl", "Qdghl", "Ighl"];

%   folder tag                       data     task         rats               fitType    models   max_sessions
runSets = { ...
    'allblock_unstr_max100_rats',    data_ub, '4ABunstr',  blocked_rats,      'expert',  compare, 100; ...
    'allblock_str_max100_rats',      data_sb, '4ABstr',    str_rats,          'expert',  compare, 100; ...
    'allblock_unstr_rats',           data_ub, '4ABunstr',  blocked_rats,      'expert',  Qseries, Inf; ...
    'allblock_str_rats',             data_sb, '4ABstr',    str_rats,          'expert',  Qseries, Inf; ...
    'allblock_weekly_unstr_rats',    data_ub, '4ABunstr',  weekly_unstr_rats, 'daywise', Qseries, Inf; ...
    'allblock_weekly_str_rats',      data_sb, '4ABstr',    weekly_str_rats,   'daywise', Qseries, Inf};

sess_seed = 1;         % seed for the random sessions when max_sessions applies
beta_plausible_ub = 20; % random starts of beta are drawn below this (hard limit: modelParamBounds)
fitData = 'B';
today = char(datetime("now", "Format", "yyyyMMdd"));

%% Stop before writing anything if a fit folder is already in use

for s = 1 : size(runSets, 1)
    for fitModel = runSets{s, 6}
        savepath = sprintf('%s%s_%s/%s_%s_%s/', fitroot, today, runSets{s, 1}, today, fitData, fitModel);
        if exist(savepath, 'dir') == 7 && numel(dir(savepath)) > 2
            error('%s is not empty', savepath);
        end
    end
end

%% Write the fit folders

cmds = {};
loaded = '';
for s = 1 : size(runSets, 1)
    [tag, dataFile, task, rats, fitType, modelList, max_sessions] = runSets{s, :};
    run_dir = [today '_' tag];

    if ~strcmp(loaded, dataFile)
        load([datadir dataFile], 'rMABpre');
        loaded = dataFile;
    end
    ratNames = string({rMABpre.ratName});
    n_found = arrayfun(@(r) sum(ratNames == r), string(rats));
    assert(all(n_found == 1), 'rats not found exactly once in %s: %s', dataFile, strjoin(string(rats(n_found ~= 1)), ', '));
    subjIndices = find(ismember(ratNames, string(rats)));

    rFitParams = struct;
    rFitParams.task     = task;
    rFitParams.dataFile = dataFile;   % read by fitRatDataRCwrapper
    rFitParams.crossval = 'none';     % kfold or none or looc
    rFitParams.optim    = 'bads';     % 'bads' or 'fmin'
    rFitParams.kfolds   = 1;
    rFitParams.iters    = 5;
    rFitParams.linear_env = 1;
    rFitParams.rnd_flag = 0;

    % 'expert': sessions on days > 30 fit together (>= 300 trials, first 300)
    % 'daywise': sessions in each group of training days are fit together
    rFitParams.fitType = fitType;
    if strcmp(fitType, 'daywise')
        rFitParams.dayGroups = {1:7, 8:14, 15:21, 22:28, 29:35, 36:42, 43:49, 50:56};
        rFitParams.atleast_trials = 100; % min session length
        rFitParams.max_trials = 300;     % fit sessions up to this trial
    end
    if isfinite(max_sessions)
        rFitParams.max_sessions = max_sessions; % random subset if a rat has more (fitRatData)
        rFitParams.sess_seed    = sess_seed;
    end
    rFitParams.subjIndices = subjIndices;

    fprintf('\n%s: %d rats, %s, %s, data %s\n  %s\n', run_dir, numel(subjIndices), task, fitType, dataFile, ...
        strjoin(ratNames(subjIndices), ' '));

    for fitModel = modelList
        rFitParams.model = fitModel;
        [rFitParams.algo, fit_param_bnds, param_names] = modelParamBounds(char(fitModel));
        % rows: lb, ub, plausible lb, plausible ub (random starts), start if iters == 1
        plausible = fit_param_bnds;
        is_beta = param_names == "beta";
        plausible(2, is_beta) = min(plausible(2, is_beta), beta_plausible_ub);
        rFitParams.param_bnds = [fit_param_bnds; plausible; mean(plausible, 1)];

        fit_dir  = sprintf('%s_%s_%s', today, fitData, fitModel);
        savepath = [fitroot run_dir '/' fit_dir '/'];
        mkdir([savepath 'Jobs']);
        save([savepath 'rFitParams.mat'], 'rFitParams');
        copyfile(slurm_file, savepath);

        if fitModel == "Gduhl", t_lim = '14-00:00'; else, t_lim = '3-00:00'; end
        cmds{end+1} = sprintf('cd %sJobs/ && sbatch -J %s_%s -t %s --array=1-%d %s %s/%s', ...
            savepath, fitData, fitModel, t_lim, numel(subjIndices), slurm_file, run_dir, fit_dir); %#ok<SAGROW>
    end
end

fprintf('\nSubmit with:\n%s\n', strjoin(cmds, newline));
