#!/usr/bin/env zsh

### Job name
#SBATCH --job-name=AP_RL

### File for the output
#SBATCH --output=slurm_outputs/testing_bg_model_pid_replace_2param_12_horizon.txt

### Time your job needs to execute
#SBATCH --time=24:00:00

### Request one gpu per node
#SBATCH --gres=gpu:volta:1

### Request CPUs
### #SBATCH --cpus-per-task=4 commented out to see if it has impact on the performance

### Memory your job needs per node, e. g. 1 GB
#SBATCH --mem=64G

### Submiting to the thesis project
#SBATCH --account=thes1297

### The last part consists of regular shell commands:
source /home/ig141422/Desktop/deep_rl_pip/bin/activate

### Execute your applications
python rlkit_run.py --model_path "/rwthfs/rz/cluster/home/ig141422/Desktop/saved_models_sweep_bayes_6/all_models_test_new_checkpoint_worthy-sweep-216_20221208_112928.pt" --x_scaler_path "/rwthfs/rz/cluster/home/ig141422/Desktop/saved_models_sweep_bayes_6/all_models_test_new_worthy-sweep-216_20221208_112928_std_scaler_x.bin" --y_scaler_path "/rwthfs/rz/cluster/home/ig141422/Desktop/saved_models_sweep_bayes_6/all_models_test_new_worthy-sweep-216_20221208_112928_std_scaler_y.bin" --reward_function "magni_cgm" --number_of_seed 1 --reward_function_param 3 --base_name "adolescent7_model_bilstm_magni_cgm" --pred_type "replace" --use_bg_prediction "True" --model_type "bilstm"