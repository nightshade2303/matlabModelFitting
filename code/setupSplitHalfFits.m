% setupSplitHalfFits.m
% Split-half fits of the expert sessions (fitType 'splithalf' in fitRatData):
% each rat's expert sessions (days > 30, >= 300 trials, no NaN) are sorted by
% day and split by position, 1st/3rd/5th/... -> half A (group 1),
% 2nd/4th/... -> half B (group 2), and each half is fit on its own.
% All other settings are copied from the expert fits, so the halves can be
% compared with each other and with the full expert fit.
%
% Writes rFitParams.mat (+ Jobs/) for each cohort and prints the sbatch
% commands. Load the results with loadFitParams (groups 1 / 2 = halves A / B).

codedir = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/code/';
fitroot = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/output/r_fits/';
slurm_file = [codedir 'rMAB_submit.sh'];

model = 'Qdghl';
% cohort: expert fit folder (settings copied), data file, folder tag, job name
cohorts = struct( ...
    'expert_dir', {[fitroot '20261114_allblock_unstr_rats/20261115_B_' model '/'], ...
                   [fitroot '20261114_allblock_str_rats/20261115_B_' model '/']}, ...
    'dataFile',   {'rMABpre_20261113.mat', 'rMABstr_20261113.mat'}, ...
    'tag',        {'unstr', 'str'}, ...
    'job',        {'SH_ub', 'SH_sb'});

today = char(datetime("now", "Format", "yyyyMMdd"));
cmds = {};
for c = 1 : numel(cohorts)
    E = load([cohorts(c).expert_dir 'rFitParams.mat'], 'rFitParams');
    rFitParams = E.rFitParams;
    assert(strcmp(rFitParams.fitType, 'expert'), '%s is not an expert fit', cohorts(c).expert_dir);
    rFitParams.fitType  = 'splithalf';
    rFitParams.dataFile = cohorts(c).dataFile;

    run_dir = sprintf('%s_splithalf_%s_rats', today, cohorts(c).tag);
    fit_dir = sprintf('%s_B_%s', today, model);
    savepath = [fitroot run_dir '/' fit_dir '/'];
    if exist(savepath, 'dir') == 7 && numel(dir(savepath)) > 3
        error('%s is not empty', savepath);
    end
    mkdir([savepath 'Jobs']);
    save([savepath 'rFitParams.mat'], 'rFitParams');
    copyfile(slurm_file, savepath);

    n_subj = numel(rFitParams.subjIndices);
    fprintf('%s: %d subjects, %s, data %s\n', savepath, n_subj, rFitParams.task, rFitParams.dataFile);
    cmds{end+1} = sprintf('cd %sJobs/ && sbatch -J %s -t 3-00:00 --array=1-%d %s %s/%s', ...
        savepath, cohorts(c).job, n_subj, slurm_file, run_dir, fit_dir); %#ok<SAGROW>
end
fprintf('\nSubmit with:\n%s\n', strjoin(cmds, newline));
