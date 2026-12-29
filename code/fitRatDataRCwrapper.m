function rFitResult = fitRatDataRCwrapper(dataPath,fitPath,subj_id)
%fitHumanDataRCwrapper load params file, data file and save fits

addpath('./HelperFunctions/');

% load fitParams
load([fitPath,'rFitParams.mat'], 'rFitParams');

switch rFitParams.optim
    case 'bads'
        addpath(genpath('./bads-master/'));
    case 'fmin'
        addpath('./fminsearchbnd/');
end

% load dataset: rFitParams.dataFile (a file in dataPath holding rMABpre) if
% set, else the default below
if isfield(rFitParams, 'dataFile')
    load([dataPath, rFitParams.dataFile], 'rMABpre');
else
    % load([dataPath,'rMABstr_20261113.mat'], 'rMABpre');
    load([dataPath,'rMABpre_20261113.mat'], 'rMABpre');
end
% load([dataPath,'rMABdat_20260212.mat'], 'rMABlesions');

% Gduhl takes days per rat: save finished iterations so a crashed job can resume
% (one fit per rat only; several groups would overwrite each other's checkpoint)
fit_type = 'expert';
if isfield(rFitParams, 'fitType'), fit_type = rFitParams.fitType; end
if strcmp(char(rFitParams.model), 'Gduhl') && strcmp(rFitParams.crossval, 'none') && strcmp(fit_type, 'expert')
    rFitParams.ckptFile = [fitPath, 'ckpt_' num2str(subj_id) '.mat'];
end

% fit session
% rFitResult = fitRatData(rMABstr, rFitParams, subj_id);
% rFitResult = fitRatData(rMABlesions, rFitParams, subj_id);
rFitResult = fitRatData(rMABpre, rFitParams, subj_id);
% 
% save result
save([fitPath,'rFit_' num2str(subj_id)], 'rFitResult');
if isfield(rFitParams, 'ckptFile') && exist(rFitParams.ckptFile, 'file') == 2
    delete(rFitParams.ckptFile);
end

end