function [simParams, clipped, raw] = pcScoresToParams(sc, pc, fixed, model_bnds)
%PCSCORESTOPARAMS  Parameter sets from PC scores of the expert PCA (setupPairGrid PC designs).
%
%   [simParams, clipped, raw] = pcScoresToParams(sc, pc, fixed, model_bnds)
%
% Inputs
%   sc          n_sets x n_pcs PC scores (PCs not varied = 0, i.e. at the mean)
%   pc          struct from setupPairGrid: coeff (params x PCs), mu, sd
%               (z-scoring of the PCA params) and param_idx (their model
%               param indices)
%   fixed       1 x n_params values of the params outside the PCA
%   model_bnds  2 x n_params [lb; ub] model bounds
%
% Outputs
%   simParams   n_sets x n_params, PCA params = mu + sd .* (sc * coeff'),
%               clipped to the model bounds
%   clipped     n_sets x 1 true where any param was clipped
%   raw         simParams before clipping

n = size(sc, 1);
raw = repmat(fixed, n, 1);
raw(:, pc.param_idx) = pc.mu + pc.sd .* (sc * pc.coeff');
simParams = min(max(raw, model_bnds(1, :)), model_bnds(2, :));
clipped = any(raw ~= simParams, 2);

end
