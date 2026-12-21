function sess_idx = expertSessions(rd, trials)
% expert sessions of one rat, as fitType 'expert' in fitRatData:
% dayOfTraining > 30, at least numel(trials) trials, and no NaN choice or
% reward within trials. rd: one element of rMABpre. Returns a column of
% session indices.
if nargin < 2
    trials = 1:300;
end
if ~isfield(rd, 'dayOfTraining')
    error('expertSessions: %s has no dayOfTraining field, so expert days cannot be selected.', ...
        string(rd.ratName));
end
sess_idx = find(rd.dayOfTraining > 30 & rd.trialNums >= numel(trials));
nan_sess = any(isnan(rd.choices(sess_idx, trials)) | isnan(rd.rewards(sess_idx, trials)), 2);
sess_idx = sess_idx(~nan_sess);
sess_idx = sess_idx(:);
end
