function missing = mergeParamRecReps(simRecPath)
%MERGEPARAMRECREPS  Combine single-rep recovery results into one _result.mat.
%
%   missing = mergeParamRecReps(simRecPath)
%
% simRecPath  path of one pair's input file without '.mat', e.g.
%             .../output/r_recovery/<folder>/sim-Bduhl_fit-Gduhl_50
%             or a recovery folder: then every pair with _result_<rep>.mat
%             files in it is merged.
%
% Reads <simRecPath>_result_<rep>.mat (rep = 1..n_reps, written by
% paramRecoveryRCwrapper(simRecPath, rep)) and saves <simRecPath>_result.mat
% with the same variables as a full run: recParams, simParams, rec_nll,
% rec_pR2, rec_aic, rec_bic, rec_info, n_reps. Missing reps are NaN rows
% (empty cells in rec_info) and are listed in missing_reps in the saved
% file; the resubmit array for them is printed.

% folder mode: merge every pair that has per-rep result files
if exist(simRecPath, 'dir') == 7
    files = dir(fullfile(simRecPath, '*_result_*.mat'));
    names = regexp({files.name}, '^(.*)_result_\d+\.mat$', 'tokens', 'once');
    names = unique(cellfun(@(c) c{1}, names(~cellfun(@isempty, names)), 'UniformOutput', false));
    missing = struct;
    for k = 1 : numel(names)
        m = mergeParamRecReps(fullfile(simRecPath, names{k}));
        missing.(matlab.lang.makeValidName(names{k})) = m;
    end
    return;
end

load([simRecPath '.mat'], 'n_reps');

recParams = []; simParams = [];
rec_nll = NaN(n_reps,1); rec_pR2 = NaN(n_reps,1);
rec_aic = NaN(n_reps,1); rec_bic = NaN(n_reps,1);
rec_info = cell(n_reps,1);
missing = [];

for rp = 1 : n_reps
    f = sprintf('%s_result_%d.mat', simRecPath, rp);
    if exist(f, 'file') ~= 2
        missing(end+1) = rp; %#ok<AGROW>
        continue;
    end
    try
        R = load(f, 'recParams','simParams','rec_nll','rec_pR2','rec_aic','rec_bic','rec_info','rep');
        assert(R.rep == rp, 'file holds rep %d', R.rep);
    catch err
        warning('could not read %s (%s)', f, err.message);
        missing(end+1) = rp; %#ok<AGROW>
        continue;
    end
    if isempty(recParams) % size the param arrays from the first file found
        recParams = NaN(n_reps, size(R.recParams,2));
        simParams = NaN(n_reps, size(R.simParams,2));
    end
    recParams(rp,:) = R.recParams;
    simParams(rp,:) = R.simParams;
    rec_nll(rp) = R.rec_nll;
    rec_pR2(rp) = R.rec_pR2;
    rec_aic(rp) = R.rec_aic;
    rec_bic(rp) = R.rec_bic;
    rec_info(rp) = R.rec_info;
end

[~, name] = fileparts(simRecPath);
if numel(missing) == n_reps
    warning('%s: no rep results found, nothing saved', name);
    return;
end

missing_reps = missing;
save([simRecPath '_result.mat'],'recParams','simParams','rec_nll','rec_pR2','rec_aic','rec_bic','rec_info','n_reps','missing_reps');

if isempty(missing)
    fprintf('%s: merged all %d reps\n', name, n_reps);
else
    fprintf('%s: merged %d of %d reps; missing reps saved as NaN\n', name, n_reps - numel(missing), n_reps);
    fprintf('  resubmit with --array=%s\n', strjoin(string(missing), ','));
end
end
