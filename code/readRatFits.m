function bigStruct = readRatFits(metric, basepath, datapath, datatype, modelList)
% READRATFITS  Compile model-fit results across rats and model classes.
%
% Rats are matched across model classes by ratName. Any rat that does not
% have a fit file for EVERY model in modelList is dropped, so that the
% per-model arrays are the same length and refer to the same animals in the
% same order before AIC/BIC comparison.
% For the ub/uu/sb cohorts, only rats listed in expertRats are kept.

    best_model = zeros(1,length(datatype));
    bigStruct = struct;
    idx = 1;
    for which_data = datatype
        fitData = datapath(datatype==which_data);

        model_struct = struct;
        jj = 1;
        for fitModel = modelList

            if contains(fitModel,"Q")
                % index         1       2       3      4    5     6      7       8
                param_names = ["lr","lambda","decay","q0","ucb","beta","sty","lr-sty","sty-lambda"];
            elseif contains(fitModel,"B")
                % index         1       2       3     4    5     6      7
                param_names = ["lr","lambda","decay","mu0","ucb","beta","sty","lr-sty","sty-lambda"];
            elseif contains(fitModel,"G")
                % index           1         2      3     4      5       6
                param_names = ["lambda","trials","mu0","ucb","beta","sty","lr-sty","sty-lambda"];
            elseif contains(fitModel, "I")
                % index          1      2     3       4      5     6
                param_names = ["gamma","c","lambda","beta","sty","lr-sty","sty-lambda"];
            elseif contains(fitModel, "4")
                % index         1       2       3      4    5     6      7     8    9     10    11
                param_names = ["lr","lambda","decay","q1","q2","q3","q4","ucb","beta","sty","sty-lambda"];
            end

            % load files from model folder
            % get models from folder
            resultpath = sprintf('%s%s*_%s', basepath, char(fitData), char(fitModel));
            arr_fnames = dir(string(resultpath) + filesep + "rFit_*.mat");   % filesep: also runs on the Linux server
            tmp = num2cell(string({arr_fnames.name}));
            [arr_fnames.name] = tmp{:};

            if isempty(arr_fnames)
                fnames = strings(0,1);
            else
                fnames = strcat(strcat(string({arr_fnames.folder}'), filesep), vertcat(arr_fnames.name));
            end
            result_id = zeros(1, length(fnames));
            result_subjid = zeros(1, length(fnames));
            result_aic = zeros(1, length(fnames));
            result_bic  = zeros(1, length(fnames));
            result_nll = zeros(1, length(fnames));
            result_prsq = zeros(1, length(fnames));
            result_ratname = strings(1, length(fnames));
            result_params = zeros(length(fnames), length(param_names));
            result_n_trials = zeros(1, length(fnames));
            result_valid = false(1, length(fnames));   % usable fit (nonzero, non-NaN nll)

            % read files and compile all model results
            for ii = 1:length(fnames) % this is how many rats were fit

                load(fnames(ii), "rFitResult");
                result_id(ii) = rFitResult.id;
                result_subjid(ii) = rFitResult.subjIndex;
                if ~isfield(rFitResult, 'aic')
                    rFitResult.aic = NaN;
                end
                if ~isfield(rFitResult, 'bic')
                    rFitResult.bic = NaN;
                end
                % one fit per rat expected (fitType 'expert'); weekly/daywise
                % fits store one nll per day group and can't be compared here
                if ~isscalar(rFitResult.nll)
                    fit_type = "unknown";
                    if isfield(rFitResult, 'fitType')
                        fit_type = string(rFitResult.fitType);
                    end
                    error('readRatFits:notSingleFit', ...
                        ['%s has %d nll values (fitType ''%s''), but readRatFits expects one fit per rat. ' ...
                         'Is %s a weekly/daywise fit folder?'], ...
                        fnames(ii), numel(rFitResult.nll), fit_type, fitData);
                end
                if isnan(rFitResult.nll)||(rFitResult.nll == 0)
                    result_valid(ii) = false;
                    result_aic(ii) = NaN;
                    result_bic(ii) = NaN;
                    result_nll(ii) = NaN;
                    result_prsq(ii) = NaN;
                    result_params(ii, :) = NaN;
                    result_n_trials(ii) = NaN;
                else
                    result_valid(ii) = true;
                    result_aic(ii) = rFitResult.aic;
                    result_bic(ii) = rFitResult.bic;
                    result_nll(ii) = rFitResult.nll;
                    result_prsq(ii) = rFitResult.pR2;
                    try
                        result_n_trials(ii) = rFitResult.nTrials;
                    catch
                        result_n_trials(ii) = NaN;
                    end
                    try
                        result_params(ii, :) = squeeze(rFitResult.params)';
                    catch
                        disp(size(squeeze(rFitResult.params)));
                        disp(fitModel);
                        disp(fnames(ii));
                    end
                end
                result_ratname(ii) = string(rFitResult.ratName);

            end
            model_struct(jj).model = fitModel;
            model_struct(jj).id = result_id;
            model_struct(jj).ratName = result_ratname;
            model_struct(jj).subjIndex = result_subjid;
            model_struct(jj).aic = result_aic;
            model_struct(jj).bic = result_bic;
            model_struct(jj).nll = result_nll;
            model_struct(jj).prsq = result_prsq;
            model_struct(jj).params = result_params;
            model_struct(jj).valid = result_valid;
            model_struct(jj).param_names = param_names;
            model_struct(jj).ntrials = result_n_trials;
            jj=jj+1;
        end

        % ---- keep only rats that were fit under every model class ----
        % Rats present for some but not all models in modelList are dropped,
        % so every model_struct entry ends up with the same rats in the same
        % order (required for the across-model min() below).
        nModels = length(modelList);
        commonRats = model_struct(1).ratName;
        for jj = 2:nModels
            commonRats = intersect(commonRats, model_struct(jj).ratName, 'stable');
        end
        commonRats = reshape(commonRats, 1, []);

        allRats = unique([model_struct(1:nModels).ratName], 'stable');
        missingRats = setdiff(allRats, commonRats, 'stable');
        if ~isempty(missingRats)
            missingIn = strings(1, numel(missingRats));
            for kk = 1:numel(missingRats)
                absent = arrayfun(@(m) ~ismember(missingRats(kk), m.ratName), ...
                                  model_struct(1:nModels));
                missingIn(kk) = missingRats(kk) + " (no " + ...
                                strjoin(string(modelList(absent)), ", ") + ")";
            end
            warning('readRatFits:incompleteRats', ...
                    '%s: dropping %d rat(s) without fits for all model classes: %s', ...
                    char(fitData), numel(missingRats), strjoin(missingIn, '; '));
        end

        % ---- also drop rats with an unusable fit under any model class ----
        % Unusable = nll of 0, nll NaN, or empty aic (flagged at load time).
        % A zero nll is a failed/degenerate fit, not a perfect one, so the rat
        % is removed from the comparison entirely rather than only from the
        % model it failed under.
        locMat = zeros(nModels, numel(commonRats));
        validMat = false(nModels, numel(commonRats));
        for jj = 1:nModels
            [~, loc] = ismember(commonRats, model_struct(jj).ratName);  % first match per rat
            locMat(jj, :) = loc;
            if ~isempty(loc)
                validMat(jj, :) = model_struct(jj).valid(loc);
            end
        end
        keep = all(validMat, 1);

        if any(~keep)
            badIdx = find(~keep);
            badRats = commonRats(badIdx);
            badIn = strings(1, numel(badIdx));
            for kk = 1:numel(badIdx)
                bad = ~validMat(:, badIdx(kk));
                badIn(kk) = badRats(kk) + " (bad fit in " + ...
                            strjoin(string(modelList(bad)), ", ") + ")";
            end
            warning('readRatFits:badFits', ...
                    '%s: dropping %d rat(s) with zero/NaN nll: %s', ...
                    char(fitData), numel(badRats), strjoin(badIn, '; '));
        end

        % ---- keep only the rats used for expert analyses (expertRats) ----
        % applies to the ub/uu/sb cohorts; other datatypes (e.g. lesion
        % groups dls/dms/sham) are not filtered
        if ismember(which_data, ["ub", "uu", "sb"])
            listed = ismember(commonRats, string(expertRats(which_data)));
            if any(keep & ~listed)
                fprintf('readRatFits %s: excluding %d rat(s) not in expertRats: %s\n', ...
                        which_data, sum(keep & ~listed), strjoin(commonRats(keep & ~listed), ', '));
            end
            keep = keep & listed;
        end

        commonRats = commonRats(keep);
        locMat = locMat(:, keep);

        % subset each model's results to the kept rats, in commonRats order
        for jj = 1:nModels
            loc = locMat(jj, :);
            model_struct(jj).id        = model_struct(jj).id(loc);
            model_struct(jj).ratName   = model_struct(jj).ratName(loc);
            model_struct(jj).subjIndex = model_struct(jj).subjIndex(loc);
            model_struct(jj).aic       = model_struct(jj).aic(loc);
            model_struct(jj).bic       = model_struct(jj).bic(loc);
            model_struct(jj).nll       = model_struct(jj).nll(loc);
            model_struct(jj).prsq      = model_struct(jj).prsq(loc);
            model_struct(jj).params    = model_struct(jj).params(loc, :);
            model_struct(jj).valid     = model_struct(jj).valid(loc);
            model_struct(jj).ntrials   = model_struct(jj).ntrials(loc);
        end

        if isempty(commonRats)
            warning('readRatFits:noCommonRats', ...
                    '%s: no rat has a usable fit under all model classes; nothing to compare.', ...
                    char(fitData));
            best_model(datatype == which_data) = NaN;
            bigStruct(idx).model_struct = model_struct;
            bigStruct(idx).best_params = [];
            bigStruct(idx).ratName = commonRats;
            idx = idx+1;
            continue
        end

        [~, min_metric] = min(vertcat(model_struct(1:nModels).(metric)), [], 1);
        metric_hist = histcounts(min_metric, 1:nModels+1, 'Normalization', 'count');
        [~, best_model(datatype == which_data)] = max(metric_hist);
        bigStruct(idx).model_struct = model_struct;
        bigStruct(idx).best_params = model_struct(best_model(datatype == which_data)).params;
        bigStruct(idx).ratName = commonRats;
        idx = idx+1;
    end
end