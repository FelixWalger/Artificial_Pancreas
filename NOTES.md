# Artificial Pancreas

(Juli 2023)

## Folder Structure and Directories

[comment]: <> ()

- **blood_glucose_prediction**: (not looked through yet) Maciejs Master Thesis implementation 
- **data_from_runs**: saved and relevant(not yet,folder has to be cleaned) data from the runs of rlkit_run.py
  - you can use notebook (output-moving) to transfer data from simglucose/output to here
- **documents**: Documentation
  - code_tutorial
  - simglucose_diff: shows changes from simglucose to the original simglucose
  - simglucose_with_SAC: folder structure of simglucose(=rl+rlkit+simglucose)
  - patient_meta_data: parameters with definition/explenation and Unit
  - Master thesis
  - papers: reference paper from Fox et al. for RL4BG and UVA/Padova simulator
  - screenshots: some pictures, where are they from?
- **diagrams:** some DrawIO diagrams, especially to visualize the import structure of simglucose and to visualize the SAC
-**maciej_notebooks:** not looked through them yet, not final version, notebooks might not work because of the changed directories and missing output folders, 
Maciej will explain later which ones are relevant
- **notebooks**:
  - plot-DataFromRun can be used to evaluate a run, vizualize the output file
  - Jingyi: has implementend the different methods from the thesis in the notebooks; results are saved in extra folder 
    - Performence baseline (conventional Controller): PID, PID-MA and Basal-bolus (in controllers) 
    - DQN-Methods: oracle-q and gru-q
    - SAC-Methods: sac (basically the same as in simglucose; e.g. update=do_training) , sac-ma, oracle-sac(with parameter use_ground_truth)
- RL4BG: GitLab repo of the ref paper (not changed?)
  - https://gitlab.eecs.umich.edu/mld3/rl4bg
  - Fox, Ian, et al. "Deep reinforcement learning for closed-loop blood glucose control." Machine Learning for
  Healthcare Conference. PMLR, 2020.
  - is not really needed her
- **simglucose: the actual closed loop artifical pancreas simulator project**
(for structure: look at documents/simglucose_for_AP and drawIO/AP-Simglucose_files-import-structure)
  - output: save output of runs (from rlkit_run.py) temporarily here
  - rl: **reward_functions** and rlkit_platform
  - rlkit: reinforcement learning part, according to the ref paper; using only SAC here, RL4BG has more models
  - simglucose: the modified python implementation of the **diabetes simulator**
    - orignal implementation: https://github.com/jxx123/simglucose
    - modified according to the ref paper of Fox et al.
    - for structure: look at documents/simglucose_diff
  - **rlkit_run.py**: main run script

- deep_rl_env.yml: conda environment based on this file
- requirements: maybe not up to date, currently yml is used to creat the python environment

Repo copied from: https://git.rwth-aachen.de/maciejcn/jy-master-thesis


## Output Files
(._snapshot_mode == "gap_and_last")

- **eval_itr_{}.pkl:** 'MakeDeterministic' object, evaluation params(eval_policy), used for simulation/ load model
- eval_params.pkl: dict, all evaluation params of last epoch, can be used for simulation
- **cache_itr_{}.pkl:** dict, params of the model (qf, vf, target_vf, alpha, policy), used for warm start
- params.pkl: dict, all params of the last epoch 
- **optim_itr_{}.pkl:** dict, params(qf_optim, vf_optim, policy_optim, alpha_optim)
- **best_itr={}.pkl:** number of the best trainings iteration according to evaluations
- debug.log:
- extra_data.pkl: dict with keys epoch and env
- **progress.csv:** epochs data from the logger (Risk, MinBG Value .... per Epoch)
- simulate_best.pkl
- **simulate_best_{}.pkl**: DataFrame, results of the simulation runs of the best iterations model (also finish mod)

use the "clening_output_folders" notebook to remove al unnecessary files of the not best iterations!

use the "output_moving" notebook to save files in the data_from_runs directory!

### keys in progress.csv and for wandb log:

Saved statistics from SAC (in do_training, updated every step): "Save some statistics for eval using just one batch."
- 'QF Loss', 'VF Loss', 'Policy Loss', 
- 'Q Predictions Mean', Q Predictions Std','Q Predictions Max','Q Predictions Min',
- 'V Predictions Mean','V Predictions Std','V Predictions Max','V Predictions Min', 
- 'Log Pis Mean','Log Pis Std','Log Pis Max','Log Pis Min': 
- 'Policy mu Mean','Policy mu Std','Policy mu Max','Policy mu Min', 
- 'Policy log std Mean', 'Policy log std Std','Policy log std Max''Policy log std Min', 
- 'QF Gradient','VF Gradient', 'Policy Gradient','Gradient', 
- 'Alpha','Alpha Loss',

get_generic_path_information (in eval_util, called by evaluation in rl_algorithm):
- 'Test Rewards Mean','Test Rewards Std','Test Rewards Max','Test Rewards Min', 
- 'Test Returns Mean','Test Returns Std','Test Returns Max','Test Returns Min', 
- 'Test Actions Mean','Test Actions Std','Test Actions Max','Test Actions Min', 
- 'Num Paths': 1
- 'Exploration Rewards Mean','Exploration Rewards Std','Exploration Rewards Max','Exploration Rewards Min',
- 'Exploration Returns Mean','Exploration Returns Std','Exploration Returns Max','Exploration Returns Min',
- 'Exploration Actions Mean', Exploration Actions Std','Exploration Actions Max','Exploration Actions Min', 

Evaluate (in rl_algo)
- 'Risk': average (clarke) risk
- 'MagniRisk': average magni risk 
- 'Glucose': mean bg value
- 'MinBG': minimum bg value
- 'MaxBG': max bg value
- 'Insulin': mean insulin given at one time
- 'MinIns': min insulin given at one time
- 'MaxIns': max insulin given at one time
- 'GLen': length of bg-measurement-hist (2881= number of eval steps= 10 days)
- 'Euglycemic': percentage of time in target range
- 'Hypoglycemic': percentage of time (bg<70)
- 'Hyperglycemic': percentage of time (bg>180)
- 'AverageReturn': average return for paths

In Try to eval (in rl_algo): 
- 'Number of train steps total': one train step in first iteration and 5760 in every other (summarized)
- 'Number of env steps total'= epoch * num_steps_per_epoch
- 'Number of rollouts total' -> difference to Number of rollouts total of the last iteration -1 is the number of terminations (early stoppings)?
- 'Train Time (s)',
- '(Previous) Eval Time (s)', 
- 'Sample Time (s)', 
- 'Epoch Time (s)' = Train+Sample+Epoch Time
- 'Total Train Time (s)'
- 'Epoch': number of iteration

### keys for simulation results:

