#  Artificial pancreas

(Beginning of 2023)

Simulation of a closed-loop Blood Glucose Controller

## To get started
- create a conda environment based on the deep_rl_env.yml file: conda env create -f deep_rl_env.yml
- activate it: conda activate deep_rl
- install pyTorch: https://pytorch.org/get-started/locally/
- install simglucose package with the command: pip install -e simglucose

For git: windows and linux
- git config core.autocrlf true

## where to finde helpful documentation
- Code_tutorial.docx in the documents folder
- folder structure in NOTES.md
- visualization in the diagrams folder
- How to work on the INDA-Server? In documents


## Usage
- Launch experiments from the Simglucose directory by executing **simglucose/rlkit_run.py** (or use Notebooks)
- you may have problems with using Windows
- The RL4BG folder is not used! The core of the project is in the simglucose folder (which confusingly includes another folder with name simglucose, which is the simulator)


- Right now different RL-Algorithms are implemented: Soft Actor-Critic (SAC), Oracle-SAC (ground truth state) and SAC-MA (hybrid closed loop control with meal announcement)  
  - Support of meal announcements is controlled by the parameter `residual_bolus` in simglucose/rlkit_run.py
  - Support of ground truth state is controlled by the parameter `use_ground_truth` in simglucose/rlkit_run.py
  - SAC2 is not working yet
- Using **custom reward function** requires
  - adding the reward function in simglucose/rl/reward_functions
  - defining the mapping between the reward name and the function in 
  `def reward_name_to_function` in simglucose/rl/rlkit_platform.py
  - setting `reward_fun` in simglucose/rlkit_run.py to the reward name

- Choice of patients is controlled by `person_options`
- Choice of seeds is controlled by `seed_options`


## Sources
- original simglucose (2013) implementation: https://github.com/jxx123/simglucose
- RL4BG: https://gitlab.eecs.umich.edu/mld3/rl4bg
  - including simglucose modified (2018) according to the ref paper:
  - Fox, Ian, et al. "Deep reinforcement learning for closed-loop blood glucose control." Machine Learning for
    Healthcare Conference. PMLR, 2020.
- soft actor critic (SAC2) pytorch implementation: https://github.com/rail-berkeley/rlkit/blob/master/rlkit/torch/sac/sac.py

The folder RL4BG is just a copy of the original repo (???) and is not used here!

This Repo is copied from https://git.rwth-aachen.de/maciejcn/jy-master-thesis
and changed afterwards




