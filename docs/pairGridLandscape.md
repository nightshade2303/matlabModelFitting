# Pairwise parameter-grid reward landscape

This analysis asks which model parameters earn the most reward inside the range of parameters the rats actually have.

For each pair of the model's free parameters:
- the two parameters are varied over a 100 × 100 grid;
- the other parameters are held at the rats' median values;
- every grid point is simulated for 100 sessions of 300 trials (2 blocks of 150 trials);
- this is done separately in the unstructured (`unstr`) and the structured (`str`) environment.

The average reward of each session is saved. Choices and trial-by-trial rewards are not saved.

For Qdghl there are 7 free parameters, so there are 21 pairs and 210,000 parameter combinations per environment.

## Files

All code is in `code/`:

| file | what it does |
|---|---|
| `setupPairGrid.m` | Settings. Computes the parameter ranges, the fixed values, the grids and the sessions. Writes the run folder, `setup.mat` and `submit_pairGrid.sh`. |
| `rPairGrid_submit.sh` | Slurm script for one array task. Takes the run folder name and the environment as arguments. |
| `runPairGridChunk.m` | Simulates one chunk (one array task) and saves it. |
| `mergePairGrid.m` | Collects the chunks of one environment into a summary file. It also lists missing tasks. |

The run folder is `output/sim/<yyyyMMdd>_pairGrid_<model>/`:

```
setup.mat                      settings, ranges, grids, sessions, fits used
submit_pairGrid.sh             sbatch commands, one per environment
unstr/chunks/pairPP_chunkCC.mat  one file per array task
unstr/Jobs/                    Slurm logs (.out / .err)
str/chunks/ ...  str/Jobs/
pairGrid_unstr_summary.mat     made by mergePairGrid
pairGrid_str_summary.mat
```

### How the work is split

Each pair's 100 × 100 grid is cut into 10 strips. A strip (a "chunk") is 10 values of the pair's first parameter × all 100 values of the second, which is 1,000 combinations. One Slurm array task simulates one chunk:

```
pair  = ceil(taskID / 10)
chunk = mod(taskID - 1, 10) + 1
```

This gives 21 pairs × 10 chunks = 210 tasks per environment. A task takes about 11–12 min on 1 CPU and uses about 650 MB of memory. The whole run (both environments) takes about 80 CPU-hours. With up to 100 tasks running at once, it finishes in about 40 min per environment once the jobs start.

## How to run it

### 1. Check the settings

Open `code/setupPairGrid.m` and check the `%% settings` section:

| setting | what it controls |
|---|---|
| `simModel` | Model to simulate (`"Qdghl"`). |
| `weekly_dirs` | Fit folders that set the ranges and the fixed values. The ranges are the 5th–95th percentiles, pooled over cohorts and weeks. The fixed values are the medians. |
| `expert_dirs` | Expert fits of the same rats. Used only for the comparison table that the script prints. |
| `rats_ub`, `rats_sb` | Rats whose fits are used. |
| `expected_n` | Expected number of fits per cohort, e.g. `[88 56]` = 11 ub rats × 8 weeks and 7 sb rats × 8 weeks. The script stops with an error if the counts differ. **Update this whenever you change the rats or the fit folders.** |
| `range_mode` | `'bounds'`: each parameter spans its full model bounds (`modelParamBounds`). `'pct'`: each parameter spans the rats' `pct` percentiles (the first run). |
| `design` | `'pair'`: every pair on an `n_grid` × `n_grid` grid. `'single'`: one parameter at a time, the others at the median (1D sweep). |
| `pct` | Percentiles that set each parameter's range when `range_mode = 'pct'` (`[5 95]`). Always printed for reference. |
| `n_grid`, `n_chunks` | Set by `design`. `'pair'`: 100 grid points, 10 chunks per pair (210 tasks per env). `'single'`: 1000 grid points, 1 chunk per parameter (7 tasks per env, 1000 sets each). `n_grid` must be a multiple of `n_chunks`. Number of pairs × `n_chunks` must be 1000 or less (the cluster's maximum array size). |
| `envs`, `pure` | Environments to run. `pure = false` means each environment as run in the task (see `generateRProbSet`). |
| `n_rounds`, `n_trials_per_block`, `n_blocks_per_round` | 100 sessions, 2 blocks of 150 trials. |
| `env_seed`, `sim_seed` | Seeds for the sessions and the simulations. Keep these the same if you want results that can be compared with an earlier run. |
| `max_concurrent` | Maximum number of array tasks running at once (100). |

### 2. Run the setup

From `code/`, in MATLAB:

```matlab
setupPairGrid
```

or from a shell:

```bash
cd /mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/code
/mnt/pve/Homes/MATLAB/R2025b/bin/matlab -batch "setupPairGrid"
```

The setup takes about 1 minute and prints:
- any excluded weeks of the chosen rats;
- the number of fits per cohort;
- a table of each parameter's range and median;
- a table of where each rat's expert fit sits in these ranges (0 = 5th percentile, 1 = 95th, `*` = outside);
- the reward of the median parameters alone in each environment.

It then saves `setup.mat` and `submit_pairGrid.sh` and prints the commands to submit.

The run folder is `<yyyyMMdd>_<pairGrid|paramSweep>_<bounds|pct>_<model>`, from today's date, `design` and `range_mode`. Array jobs are named `pg_<env>` for pair grids and `ps_<env>` for 1D sweeps. If `setup.mat` already exists in it, the setup stops instead of overwriting it. To set up again on the same day, delete or rename that folder first.

### 3. (Optional) Test 2 tasks

```bash
cd /mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/code
sbatch -J pg_test --array=1-2 rPairGrid_submit.sh <run folder> unstr
```

`<run folder>` is the folder name only, e.g. `20261119_pairGrid_Qdghl`.

When the test finishes, check it:

```bash
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS
ls output/sim/<run folder>/unstr/chunks/
cat output/sim/<run folder>/unstr/Jobs/*.err
```

The test writes real chunk files. The full run skips them.

### 4. Submit everything

```bash
bash /mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/output/sim/<run folder>/submit_pairGrid.sh
squeue -u $USER
```

This submits one array per environment (`pg_unstr`, `pg_str`).

### 5. Merge

After all jobs have finished, in MATLAB from `code/`:

```matlab
runDir = '/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/output/sim/<run folder>';
Su = mergePairGrid(runDir, 'unstr');
Ss = mergePairGrid(runDir, 'str');
```

If any tasks are missing or their files can't be read, `mergePairGrid`:
- prints the task IDs and a ready-made `sbatch --array=...` command to rerun only those tasks;
- leaves those grid cells as `NaN`.

Resubmit with that command, then merge again.

## Rerunning safely

- A task whose chunk file already exists does nothing. Resubmitting a whole array therefore only redoes the missing chunks.
- A task saves to `*.tmp.mat` and renames it when the save is complete. A job that was killed leaves at most a `.tmp.mat` file, never a half-written chunk. Delete stray `.tmp.mat` files before merging.
- To redo a chunk on purpose, delete its `pairPP_chunkCC.mat` and resubmit that task ID.
- Changing settings after submitting does nothing to that run, because the tasks read only `setup.mat`. For new settings, run the setup again in a new folder.

## Output

`pairGrid_<env>_summary.mat` holds a struct `S`:

| field | contents |
|---|---|
| `mean_reward` | n_pairs × 100 × 100. Mean over sessions of the session reward. |
| `sem_reward` | Same size. SEM over the 100 sessions. |
| `pairs` | n_pairs × 2. Parameter indices of each pair. |
| `grids` | n_params × 100. Grid values of each parameter (NaN for fixed parameters). |
| `fixed` | 1 × n_params. Values of the parameters that are not varied (the medians). |
| `param_names`, `free_params`, `pct`, `range_bnds` | Parameter names, which ones are free, the percentiles, and the ranges. |
| `median_ref` | Reward of the median parameters alone. |
| `max_reward`, `chance_reward` | Expected reward of always choosing the best arm, and of choosing at random. |
| `missing_tasks` | Task IDs with no chunk file (empty when complete). |

How to read a cell: `S.mean_reward(k, i, j)` is the reward when
- parameter `S.pairs(k,1)` = `S.grids(S.pairs(k,1), i)`,
- parameter `S.pairs(k,2)` = `S.grids(S.pairs(k,2), j)`,
- and every other parameter is at `S.fixed`.

The rewards of single sessions are in the chunk files. In each chunk file:
- `sess_reward` is 1000 × 100 (combinations × sessions);
- `simParams` (1000 × n_params) and `grid_idx` (1000 × 2) say which combination each row is.

For a 1D sweep (`S.design = 'single'`), `mean_reward` and `sem_reward` are n_params × 1000, `pairs` is n_params × 1, and `S.mean_reward(k, i)` is the reward when parameter `S.pairs(k)` = `S.grids(S.pairs(k), i)` and the others are at `S.fixed`. Its chunk files have `grid_idx` 1000 × 1.

Example: a heatmap of one pair.

```matlab
load(fullfile(runDir, 'pairGrid_unstr_summary.mat'), 'S');
k = 1;                                   % pair index
pA = S.pairs(k,1); pB = S.pairs(k,2);
imagesc(S.grids(pB,:), S.grids(pA,:), squeeze(S.mean_reward(k,:,:)));
axis xy; colorbar;
xlabel(S.param_names(pB)); ylabel(S.param_names(pA));
title(sprintf('unstr: mean reward (median params %.3f)', S.median_ref.mean_reward));
```

## PC designs (`pc`, `pcpair`, `pc3`)

These designs build grids in the principal-component space of the rat fits instead of over the raw parameters.

- The PCA uses the Qdghl free parameters that vary across fits (q0 is left out), z-scored, with ub and sb pooled.
- `pc_source` chooses the fits in the PCA:
  - `'expert+weekly'` (default): the expert fits of the `expertRats` rats plus all weekly fits in `weekly_dirs`, one row per fit. Run folders get `_ew` in the name.
  - `'expert'`: the expert fits only.
- Each PC spans ±`pc_nsd` SD of its scores (default 3). The PCs that are not varied stay at 0, which puts the parameters at the pooled mean.
- `pcScoresToParams` maps scores back to parameters and clips them to the model bounds. The setup prints where each parameter starts to clip and what fraction of each grid is clipped.

| design | grid | default split | run folder / job prefix |
|---|---|---|---|
| `'pc'` | each PC in `pc_list` alone, 1000 points | 10 tasks per PC, 100 sets per task | `pcSweep` / `pc` |
| `'pcpair'` | each pair in `pc_pairs` (default `[1 2; 1 3; 2 3]`), 100 × 100 | 100 tasks per pair, 100 sets per task | `pcGrid` / `pg2` |
| `'pc3'` | each triple in `pc_triples` (default `[1 2 3]`), 50 × 50 × 50 | 500 tasks per triple, 250 sets per task (about 31 min) | `pcGrid3` / `pg3` |

PC designs use 1000 sessions per set by default. Example setup: `design = 'pc3'; setupPairGrid`.

For `'pc3'`, a chunk is a contiguous block of `n_grid^3/n_chunks` linear indices of the cube, with the first PC changing fastest. Its `grid_idx` has 3 columns.

Summaries are named `pcSweep_<env>_summary.mat`, `pcGrid_<env>_summary.mat` or `pcGrid3_<env>_summary.mat`. Besides the usual fields they contain:
- `S.pc`: the PCA, with `coeff`, `mu`, `sd`, `latent`, and the scores, source and week of every fit;
- `S.clipped`: 1 where a parameter was clipped. It has the same size as `mean_reward`, which is n_triples × 50 × 50 × 50 for `'pc3'`.

`pairs` and `grids` index PCs, not parameters. `S.grids(k, i)` is the score of PC k, and `S.grids(k, i) / sqrt(S.pc.latent(k))` gives it in SD units.

## Notes

- All grid points in one environment use the same 100 sessions, and the random number generator is reset to `sim_seed` before every combination. Differences in reward across the grid therefore come from the parameters, not from simulation noise.
- The best value in a grid is the maximum of many noisy means, so it is slightly too high. Use the area within 1 SEM of the maximum rather than the single best cell.
- With `range_mode = 'bounds'` the grids are linear over the full bounds, e.g. beta 0.01–20 has a step of about 0.2 at 100 points.
- First run, for reference (`range_mode = 'pct'`, `design = 'pair'`): `output/sim/20261119_pairGrid_Qdghl/`. It used weekly Qdghl fits of 11 ub rats (no Giratina) and 7 sb rats. Best mean reward was 0.722 in unstr and 0.725 in str, against 0.632 for the median parameters.
