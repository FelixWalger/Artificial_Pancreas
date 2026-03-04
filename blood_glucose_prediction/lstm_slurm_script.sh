#!/usr/bin/env zsh

### Job name
#SBATCH --job-name=BloodGlucosePrediction

### File for the output
#SBATCH --output=BGP_output.txt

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
source /home/ig141422/Desktop/bg_prediction_pip/bin/activate

### Execute your applications
wandb agent maciejcn/jy-master-thesis-blood_glucose_prediction/ajbr6jdw
#python blood_prediction_training.py
