% generateRatFitParams.m

%% Load dataset

% unstructured dataset
% if exist("rMABpre","var") ~= 1
%     load("../../data/rMABpre_20261113.mat", "rMABpre");
% end

% structured dataset
if exist("rMABpre","var") ~= 1
    load("../../data/rMABstr_20261113.mat", "rMABpre");
end

% lesioned dataset
% if exist("rMABlesions","var") ~= 1
%     load("../../data/rMABdat_20260212.mat", "rMABlesions");
% end

%% Initialise fit param struct and savedir

rFitParams = struct;

savedir = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/output/r_fits/20261126_allblock_weekly_str_rats/';
% savedir = '/n/home09/dhawale/Rishika/output/r_fits/20260912_allblock_unstr_rats/';
slurm_file = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/code/rMAB_submit.sh';  % change this maybe?
% slurm_file = '/n/home09/dhawale/Rishika/output/r_fits/rMAB_submit.sh';

%% Task, sess and round structure

fitName = 'sb_all';
rFitParams.task = '4ABstr';
% rFitParams.rounds = {1:100};
% trials and sessions are defined individually for each animal in fitRatData.m

% if fitting structured or lesion data - uncomment below:
% fitName = 'dls';
% rFitParams.task = '4ABunstr';

% fitName = 'str';
% rFitParams.task = '4ABstr';

% info about fitting
rFitParams.crossval = 'none'; % kfold or none or looc
rFitParams.optim = 'bads'; % 'bads' or 'fmin'
rFitParams.kfolds = 1;
rFitParams.iters = 5;
rFitParams.linear_env = 1;
rFitParams.rnd_flag = 0;

% 'expert': sessions on days > 30 fit together (>= 300 trials, first 300)
% 'daywise': sessions in each group of training days are fit together
rFitParams.fitType = 'daywise';
if strcmp(rFitParams.fitType, 'daywise')
    rFitParams.dayGroups = {1:7, 8:14, 15:21, 22:28, 29:35, 36:42, 43:49, 50:56};
    rFitParams.atleast_trials = 100; % min session length
    rFitParams.max_trials = 300; % fit sessions up to this trial
end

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

% specify subject indices - if 4ABunstr in task list then select those animals
% subjIndices = find(contains({rMABpre.task}, rFitParams.task));
% subjIndices = find(contains({rMABstr.task}, rFitParams.task));
subjIndices = find(contains({rMABpre.ratName}, weekly_str_rats));
% subjIndices = find(contains({rMABlesions.ratName}, sham_rats));

rFitParams.subjIndices = subjIndices;


%% Algo and fit details
% modelList = ["Qdgmsl", "Qdgmusl", "Qgmsl", "Qdgsl", "Qdgms"];
% modelList = ["Q","Qgmhl", "Qdmhl","Qdghl","Qdgmh", "Qdgm", "Qdgmhl", "Qdgmuhl",...
%      "Qdgmsl", "Qdgmusl", "Qgmsl", "Qdgsl", "Qdgms",...
%      "B","Bmuhl", "Bduhl", "Bdmhl","Bdmuh", "Bdmu", "Bdmuhl",...
%      "Gdmhl", "Gdmu", "Gdmuh", "Gdmuhl", "Gdmusl", "Gduhl", "Gmusl",...
%      "I", "Ih", "Ihl", "Igh", "Ighl", "Igsl"];
% modelList = ["I", "Ih", "Ihl", "Igh", "Ighl", "Igsl"];
% modelList = ["Gdmhl", "Gdmu", "Gdmuh", "Gdmuhl", "Gdmusl", "Gduhl", "Gmusl"];
modelList = ["Qdghl"];
% modelList = ["Qdghl", "Qdhl", "Qghl", "Qdgh", "Qdg", "Q", "Qd", "Qdh", "Qh", "Bduhl", "Gduhl", "Ighl"];
fitData = 'B';

for fitModel = modelList
    % rFitParams = myFitParamSet; % Copy default fit parameters - find out what this does exactly (not much?)
    rFitParams.model = fitModel;
    [rFitParams.algo, fit_param_bnds] = modelParamBounds(char(fitModel));
    rFitParams.param_bnds = [fit_param_bnds; fit_param_bnds; mean(fit_param_bnds,1)];
    
    
    %% save fit params
    fitName = [char(fitData) '_' char(fitModel)];
    
    savefolder = [char(datetime("now","Format","yyyyMMdd")), '_',  char(fitData), '_', char(fitModel), '/'];
    savepath = [savedir, savefolder];
    
    if exist(savepath, 'dir') ~= 7
        mkdir(savepath);    
        mkdir([savepath 'Jobs']);
    elseif numel(dir(savepath)) > 3
        disp('Directory is not empty...');
        return;
    end
    
    disp([savefolder(1:end-1), ' : ', num2str(length(subjIndices)), ' subjects']);
    disp(rFitParams);
    save([savepath,'rFitParams.mat'], 'rFitParams');

    copyfile(slurm_file, savepath);
end
    
for fitModel = modelList
    fitName = [char(fitData) '_' char(fitModel)];
    savefolder = [char(datetime("now","Format","yyyyMMdd")), '_',  char(fitData), '_', char(fitModel), '/'];
    savepath = [savedir, savefolder];
    %% format sbatch command
    cmd = sprintf('cd %s/Jobs/', savepath(1:end - 1));
    disp(cmd);
    cmd = sprintf('sbatch -J %s_%s -t 3-00:00 --array=5 %s %s/%s', ...
        char(fitData),char(fitModel),char(slurm_file),'20261126_allblock_weekly_str_rats',savefolder(1:end-1));
    disp(cmd);
end