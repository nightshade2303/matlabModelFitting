function [fit_nll, fit_pR2, fit_params, fit_bic, fit_aic, fit_info] = fitModel(fitParamSet, choices, rewards, num_choices)
% fit_info (struct):
%   n_obs           number of predicted trials (excl. first trial of each round and NaN padding)
%   crossval only:  fold_test_nll, fold_train_nll (kfolds x 1), fold_n_test, fold_n_train
%                   (predicted trials per fold), fold_params (kfolds x n_params)

if ~isfield(fitParamSet,'optim')
    fitParamSet.optim = 'bads';
end

if ~isfield(fitParamSet,'linear_env')
    fitParamSet.linear_env = 1;
end

if ~isfield(fitParamSet,'rnd_flag')
    fitParamSet.rnd_flag = 0;
end

fit_aic = [];
fit_bic = [];
fit_info = struct;
fit_info.n_obs = sum(~isnan(choices(:,2:end)), "all"); % trials predicted (excl. first trial and NaN padding)

% Unpack fit params
iters = fitParamSet.iters;
algo = fitParamSet.algo;
n_rounds = size(choices,1);
if strcmp(fitParamSet.crossval, 'looc')
    kfolds = n_rounds;
else
    kfolds = min([fitParamSet.kfolds, n_rounds]); % kfolds should not exceed num of rounds
end
linear_env = fitParamSet.linear_env;

param_bnds = fitParamSet.param_bnds;
n_params = size(param_bnds,2);
lb = param_bnds(1,:);
ub = param_bnds(2,:);
plb = param_bnds(3,:);
pub = param_bnds(4,:);

funNLL = @(params,algo,choices,rewards,num_choices,linear_env) calcNLL(params,algo,choices,rewards,num_choices,linear_env);

switch fitParamSet.optim
    case 'bads'
        options = bads('defaults');  
        options.Display = 'off';
    case 'fmin'
        options = optimset('fminsearch');
        % options.MaxFunEvals = 500*size(param_bnds,2);
        options.Display = 'off';
    case 'lbfgs'
        options = optimoptions('fmincon', ...
                    'Algorithm', 'interior-point', ...
                    'HessianApproximation', 'lbfgs', ...
                    'MaxIterations', 500, ...
                    'Display', 'off');        
end

rnd_nll = calcChanceNLL(choices, num_choices, fitParamSet.rnd_flag);

switch fitParamSet.crossval
    case 'none'
        % no cross-validation
        st = zeros(iters, n_params); % to store random starts
        iter_nlls = zeros(iters,1);
        iter_params = zeros(iters,n_params);

        % optional checkpoint (fitParamSet.ckptFile): finished iterations are
        % saved, and a rerun with the same data and settings continues after them
        first_iter = 1;
        use_ckpt = isfield(fitParamSet, 'ckptFile') && ~isempty(fitParamSet.ckptFile);
        if use_ckpt
            ckpt_key = {char(algo), param_bnds, iters, fitParamSet.optim, linear_env, choices, rewards};
            if exist(fitParamSet.ckptFile, 'file') == 2
                K = load(fitParamSet.ckptFile);
                if isequaln(K.ckpt_key, ckpt_key)
                    st = K.st; iter_nlls = K.iter_nlls; iter_params = K.iter_params;
                    first_iter = K.i + 1;
                    rng(K.rng_state); % same random numbers as an uninterrupted run
                    disp(['Resuming after iter ' num2str(K.i) ' of ' num2str(iters)]);
                else
                    warning('%s is from different data or settings; starting over', fitParamSet.ckptFile);
                end
            end
        end

        for i = first_iter : iters
            if iters==1 && size(param_bnds,1)>4 
                st(i,:) = param_bnds(5,:); % st params are provided by user
            else    
                st(i,:) = plb + (pub-plb).*rand(1,numel(plb)); % random start within plausible range
            end
        
            disp(['Iter ' num2str(i) ' of ' num2str(iters)]);
            switch fitParamSet.optim
                case 'bads'
                    iter_params(i,:) = bads(funNLL, st(i,:), lb, ub, plb, pub, [], options, ...
                                            algo, choices, rewards, num_choices, linear_env);
                case 'fmin'
                    iter_params(i,:) = fminsearchbnd(funNLL, st(i,:), lb, ub, options, ...
                                            algo, choices, rewards, num_choices, linear_env);
                case 'lbfgs'
                    funNLL = @(params) calcNLL(params,algo,choices,rewards,num_choices,linear_env);
                    iter_params(i,:) = fmincon(funNLL, st(i,:), [], [], [], [], lb, ub, [], options);
            end
        
            iter_nlls(i) = calcNLL(iter_params(i,:), algo, choices, rewards, num_choices, linear_env);    

            if use_ckpt
                rng_state = rng;
                tmp_file = [fitParamSet.ckptFile '.tmp.mat'];
                save(tmp_file, 'ckpt_key', 'st', 'iter_nlls', 'iter_params', 'i', 'rng_state');
                movefile(tmp_file, fitParamSet.ckptFile, 'f');
            end
        end
        [fit_nll, best_iter] = min(iter_nlls);
        fit_pR2 = 1 - fit_nll/rnd_nll;
        fit_params = iter_params(best_iter,:);
        fit_st = st(best_iter,:);
        
        n_free_params = sum(param_bnds(2,:)~=param_bnds(1,:)); % number of free params for the fit
        fit_aic = 2*fit_nll + 2*n_free_params;
        fit_bic = 2*fit_nll + log(fit_info.n_obs)*n_free_params;

    otherwise
        % cross validation
        cv_k = cvpartition(n_rounds, "KFold", kfolds);  
        k_params = zeros(kfolds,n_params);
        test_nll = zeros(kfolds,1);
        train_nll = zeros(kfolds,1);
        n_test = zeros(kfolds,1);
        n_train = zeros(kfolds,1);

        for k = 1 : kfolds
            st = zeros(iters, n_params); % to store random starts
            iter_train_nlls = zeros(iters,1);
            iter_params = zeros(iters, n_params);

            for i = 1 : iters
                if iters==1 && size(param_bnds,1)>4 
                    st(i,:) = param_bnds(5,:); % st params are provided by user
                else    
                    st(i,:) = plb + (pub-plb).*rand(1,numel(plb)); % random start within plausible range
                end

                switch fitParamSet.optim
                    case 'bads'
                        [iter_params(i,:), iter_train_nlls(i)] = bads(funNLL, st(i,:), lb, ub, plb, pub, [], options, ...
                                  algo, choices(cv_k.training(k),:), rewards(cv_k.training(k),:), num_choices, linear_env);
                    case 'fmin'
                        [iter_params(i,:), iter_train_nlls(i)] = fminsearchbnd(funNLL, st(i,:), lb, ub, options, ...
                                  algo, choices(cv_k.training(k),:), rewards(cv_k.training(k),:), num_choices, linear_env);
                    case 'lbfgs'
                        funNLL = @(params) calcNLL(params,algo,choices(cv_k.training(k),:),rewards(cv_k.training(k),:),num_choices,linear_env);
                        [iter_params(i,:), iter_train_nlls(i)] = fmincon(funNLL, st(i,:), [], [], [], [], lb, ub, [], options);
                end
            end
            [train_nll(k), best_iter] = min(iter_train_nlls);
            k_params(k,:) = iter_params(best_iter,:);
            test_nll(k) = calcNLL(iter_params(best_iter,:), algo, choices(cv_k.test(k),:), rewards(cv_k.test(k),:), num_choices, linear_env);
            n_test(k) = sum(~isnan(choices(cv_k.test(k),2:end)), "all");
            n_train(k) = sum(~isnan(choices(cv_k.training(k),2:end)), "all");
        end
        fit_info.fold_test_nll = test_nll;
        fit_info.fold_train_nll = train_nll;
        fit_info.fold_n_test = n_test;
        fit_info.fold_n_train = n_train;
        fit_info.fold_params = k_params;
        fit_nll = sum(test_nll);
        fit_pR2 = 1 - fit_nll/rnd_nll;
        fit_params = mean(k_params,1); 
        % fit_params = median(k_params,1); % alternative

        if nargout > 3 % calculate aic / bic based on averaged best fit params
            nll_for_abic = calcNLL(fit_params, algo, choices, rewards, num_choices, linear_env); 
            n_free_params = sum(param_bnds(2,:)~=param_bnds(1,:)); % number of free params for the fit
            fit_aic = 2*nll_for_abic + 2*n_free_params;
            fit_bic = 2*nll_for_abic + log(fit_info.n_obs)*n_free_params;
        end
end