function likelihoods = stateInferenceLikelihood(action, reward, c, arms)
% STATEINFERENCELIKELIHOOD observation model used by the state inference branch
%
% c is 1 x arms and already signed for each state: +c0 for the chosen arm,
% falling to -c0 for arms far from it (c = 2*c0*g - c0, g = generalisation
% profile centred on the chosen arm). The same formula therefore applies to
% every state; do not flip the sign again for unchosen arms (that is only
% right when c is one scalar for all arms, as in state_inference.py).

assert(numel(c) == arms && c(action) == c(action), 'c must have one valid value per arm');

switch reward
    case 1
        likelihoods = 0.5 * (1 + c);
    case 0
        likelihoods = 0.5 * (1 - c);
    otherwise
        error('Unhandled state inference likelihood case.');
end
end
