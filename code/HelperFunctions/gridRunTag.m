function [run_tag, job_prefix] = gridRunTag(design)
%GRIDRUNTAG  Run-folder / summary-file tag and Slurm job prefix of a setupPairGrid design.
%
%   [run_tag, job_prefix] = gridRunTag(design)
%
%   'pair'   -> pairGrid,   pg      'single' -> paramSweep, ps
%   'pc'     -> pcSweep,    pc      'pcpair' -> pcGrid,     pg2
%   'pc3'    -> pcGrid3,    pg3

switch design
    case 'pair',   run_tag = 'pairGrid';   job_prefix = 'pg';
    case 'single', run_tag = 'paramSweep'; job_prefix = 'ps';
    case 'pc',     run_tag = 'pcSweep';    job_prefix = 'pc';
    case 'pcpair', run_tag = 'pcGrid';     job_prefix = 'pg2';
    case 'pc3',    run_tag = 'pcGrid3';    job_prefix = 'pg3';
    otherwise
        error('unknown design ''%s''', design);
end

end
