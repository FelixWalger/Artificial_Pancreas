#!/bin/bash

### Maciej

source ~/anaconda3/etc/profile.d/conda.sh

conda activate deep_rl

python rlkit_run.py --model_path "../blood_glucose_prediction/saved_models/checkpoint_graceful-sweep-5_20220928_180042.pt" --reward_function "dynamic_func" --number_of_seed 3 --reward_function_param 2 --base_name "testing_bg_model_pid_replace_2param_12_horizon_dynamic_func100_server" --pred_type "replace"






