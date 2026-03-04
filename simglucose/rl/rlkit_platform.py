import numpy as np
import joblib
import pandas as pd
import os
import wandb
from collections import OrderedDict
from tqdm import tqdm
import torch
from rlkit.launchers.launcher_util import setup_logger
from rlkit.torch.sac.sac import SoftActorCritic, SoftActorCritic2
from rlkit.torch.sac.policies import (CNNTanhGaussianPolicy, GRUTanhGaussianPolicy,
                                      TanhGaussianPolicy, FancyCNNTanhGaussianPolicy)
from rlkit.torch.sac.policies import MakeDeterministic

from rlkit.torch.networks import SimpleCNNQ, SimpleGRUQ, FancyCNNQ, FlattenMlp
from simglucose.envs.simglucose_gym_env import DeepSACT1DEnv
from rl import reward_functions

from rlkit.core import eval_util, logger
import glob
import csv
import json


def reward_name_to_function(reward_name):
    """
    translate reward function name in the actual function

    :param reward_name: name of the reward function
    :type reward_name: str.
    :return: reward function
    :rtype: function (with different input parameter)
    """
    if reward_name == 'risk':
        reward_fun = reward_functions.reward_risk
    elif reward_name == 'risk_cgm':
        reward_fun = reward_functions.clarke_reward_cgm
    elif reward_name == 'risk_bg':
        reward_fun = reward_functions.clarke_reward_bg
    elif reward_name == 'risk_penalised':
        reward_fun = reward_functions.clarke_reward_extra_penalty
    elif reward_name == 'risk_penalised_low':
        reward_fun = reward_functions.clarke_reward_with_hypo_penalty60_at50
    elif reward_name == 'risk_cgm_plus7':
        reward_fun = reward_functions.clarke_reward_cgm_positive7
    ###############################
    elif reward_name == 'clarke_magni_cgm':
        reward_fun = reward_functions.clarke_magni_reward_cgm
    elif reward_name == 'magni_bg':
        reward_fun = reward_functions.magni_reward
    elif reward_name == 'magni_cgm':
        reward_fun = reward_functions.magni_reward_cgm
    elif reward_name == 'dynamic_func':
        reward_fun = reward_functions.dynamic_reward
    elif reward_name == 'dynamic_reward_delay6':
        reward_fun = reward_functions.dynamic_reward_delay6
    elif reward_name == 'dynamic_reward_delay678_avg':
        reward_fun = reward_functions.dynamic_reward_delay678_avg
    elif reward_name == 'average_future':
        reward_fun = reward_functions.average_future_reward
    else:
        raise ValueError('{} not a proper reward_name'.format(reward_name))
    return reward_fun


def create_DeepSACT1DEnv(reward_fun,variant, seeds=None):
    """
    create environment (in run_em_sac and simulate_policy)
    """
    if seeds is None:
        # seeds for training
        seeds = {'numpy': variant['base_seed'],
                 'sensor': variant['base_seed'],
                 'scenario': variant['base_seed'],
                 'patient': variant['base_seed']},

    return DeepSACT1DEnv(reward_fun=reward_fun,
                        patient_name=variant['patient_name'],
                        seeds=seeds,
                        n_hours=variant['n_hours'], norm=variant['norm'], time=variant['include_time'],
                        weekly=variant['weekly'], include_meal=variant['include_meal'],
                        fake_real=variant['fake_real'], gt=variant['use_ground_truth'],
                        fake_gt=variant['fake_gt'], suppress_carbs=variant['suppress_carbs'],
                        limited_gt=variant['limited_gt'], action_cap=variant['action_cap'],
                        action_bias=variant['action_bias'], action_scale=variant['action_scale'],
                        basal_scaling=variant['basal_scaling'],
                        announce_amount_error =variant['announce_amount_error'],
                        announce_time_error = variant['announce_time_error_std'],
                        announce_miss_prob = variant['announce_miss_prob'],
                        early_announcement=variant['early_announcement'], announcement_std=variant['announcement_std'],
                        residual_basal=variant['residual_basal'], residual_bolus=variant['residual_bolus'],
                        # carb_miss_prob=variant['carb_miss_prob'], carb_error_std=variant['carb_error_std'],
                        residual_PID=variant['residual_PID'], rolling_insulin_lim=variant['rolling_insulin_lim'],
                        reset_lim=variant['reset_lim'], termination_penalty=variant['termination_penalty'],
                        reward_bias=variant['reward_bias'], load=variant['load'],
                        use_old_patient_env=variant['use_old_patient_env'],
                        use_model=variant['use_model'], model=variant['model'],
                        model_device=variant['model_device'],
                        use_pid_load=variant['use_pid_load'], hist_init=variant['hist_init'],
                        start_date=variant['start_date'], time_std=variant['time_std'],
                        harrison_benedict=variant['harrison_benedict_sched'],
                        restricted_carb=variant['restricted_sched'], meal_duration=variant['meal_duration'],
                        unrealistic=variant['unrealistic'],
                        deterministic_meal_size=variant['deterministic_meal_size'],
                        deterministic_meal_time=variant['deterministic_meal_time'],
                        deterministic_meal_occurrence=variant['deterministic_meal_occurrence'],
                        use_custom_meal=variant['use_custom_meal'],
                        custom_meal_num=variant['custom_meal_num'], custom_meal_size=variant['custom_meal_size'],
                        update_seed_on_reset=variant['update_seed_on_reset'], source_dir=variant['source_dir'],
                        reward_fun_parameter=variant['reward_fun_parameter'],
                        recommend_glucose=variant['recommend_glucose'],
                        low_bound=variant['low_bound'], recommend_glucose_penalty=variant['recommend_glucose_penalty'],
                        recommend_amount=variant['recommend_amount'],
                        physical_activity=variant['physical_activity'], sport_intensity = variant['sport_intensity'],
                        sport_duration = variant['sport_duration'], sport_probability=variant['sport_probability'],
                        sport_time = variant['sport_time'],
                        include_hr_in_obsState=variant['include_hr_in_obsState'],
                        bg_model_params=variant['bg_model_params'], device=variant['device'])

def run_em_sac(variant):
    """
    Function that is responsible for running the experiment.
    Define environment, model, RL algorithm (incl. network structures), based on the variant dictionary
    Starts the TRAINING loop and final SIMULATION

    Args:
        variant (dict): Dictionary containing all the parameters of the experiment.
    """

    if variant['independent_init'] is not None:
        torch.manual_seed(variant['independent_init'])
    else:
        torch.manual_seed(variant['base_seed'])
    #
    # config_file = variant["config_file"]  # uncomment when config file is ready to use
    # del variant["config_file"]  # must be deleted to prevent its unnecessary logging to the terminal
    #
    setup_logger(variant['run_name'], variant=variant, log_dir=variant['log_dir'],
                  snapshot_mode='gap_and_last', snapshot_gap=variant['snapshot_gap'])

    reward_fun = reward_name_to_function(variant['reward_fun'])
    env = create_DeepSACT1DEnv(reward_fun=reward_fun,variant=variant,
                               seeds={'numpy': variant['base_seed'],
                                      'sensor': variant['base_seed'],
                                      'scenario': variant['base_seed'],
                                      'patient': variant['base_seed']},)

    obs_dim = env.observation_space.shape # N x number of samples in the observation space (N is number of channels, by default at least 2 (bg & insulin)
    action_dim = int(np.prod(env.action_space.shape))

    if variant['model_type'] == 'sac':
        if variant['use_ground_truth']:
            obs_dim = int(np.prod(obs_dim))
            qf = FlattenMlp(
                hidden_sizes=[variant['net_size'], variant['net_size']],
                input_size=obs_dim + action_dim,
                output_size=1,
                layer_norm=variant['layernorm'],
                device=variant['device']
            )
            vf = FlattenMlp(
                hidden_sizes=[variant['net_size'], variant['net_size']],
                input_size=obs_dim,
                output_size=1,
                layer_norm=variant['layernorm'],
                device=variant['device']
            )
            policy = TanhGaussianPolicy(
                hidden_sizes=[variant['net_size'], variant['net_size']],
                obs_dim=obs_dim,
                action_dim=action_dim,
                layer_norm=variant['layernorm'],
                device=variant['device']
            )
        elif variant['fancy']:
            qf = FancyCNNQ(
                input_size=[obs_dim[0] + 1, obs_dim[1]],
                output_size=1,
                device=variant['device']
            )
            vf = FancyCNNQ(
                input_size=obs_dim,
                output_size=1,
                device=variant['device']
            )
            policy = FancyCNNTanhGaussianPolicy(
                obs_dim=obs_dim,
                action_dim=action_dim,
                device=variant['device']
            )
        elif variant['rnn']:
            qf = SimpleGRUQ(
                input_size=[obs_dim[0]+1, obs_dim[1]], # +1 in the input size is caused by the action scalar
                output_size=1,
                device=variant['device'],
                hidden_size=variant['rnn_size'], # 128
                num_layers=variant['rnn_layers'], # 2
                dilation=variant['dilation'] # False
            )
            vf = SimpleGRUQ(
                input_size=obs_dim,
                output_size=1,
                device=variant['device'],
                hidden_size=variant['rnn_size'],
                num_layers=variant['rnn_layers'],
                dilation=variant['dilation']
            )
            policy = GRUTanhGaussianPolicy(
                obs_dim=obs_dim,
                action_dim=action_dim,
                device=variant['device'],
                hidden_size=variant['rnn_size'],
                num_layers=variant['rnn_layers'],
                dilation=variant['dilation']
            )
        else:
            qf = SimpleCNNQ(
                input_size=[obs_dim[0]+1, obs_dim[1]],
                output_size=1,
                device=variant['device']
            )
            vf = SimpleCNNQ(
                input_size=obs_dim,
                output_size=1,
                device=variant['device']
            )
            policy = CNNTanhGaussianPolicy(
                obs_dim=obs_dim,
                action_dim=action_dim,
                device=variant['device']
            )
        replay_buffer = None
        torch.manual_seed(variant['base_seed'])

        # old version: directories don't work
        # if variant['warm_start'] is not None and False:
        #     # assume that this gives the directory name to transfer from, if their name is available choose that, else
        #     # choose their type (child, adolescent, adult)
        #     files = os.listdir('/data/dir/{}'.format(variant['warm_start']))
        #     if '{}.pkl'.format(variant['patient_name']) in files:
        #         param_dict = joblib.load('/data/dir/{}/{}.pkl'.format(variant['warm_start'],
        #                                                               variant['patient_name']))
        #     elif '{}.pkl'.format(variant['patient_name'].split('#')[0]) in files:
        #         param_dict = joblib.load('/data/dir/{}/{}.pkl'.format(variant['warm_start'],
        #                                                               variant['patient_name'].split('#')[0]))
        #     elif '{}#001.pkl'.format(variant['patient_name'].split('#')[0]) in files:
        #         param_dict = joblib.load('/data/dir/{}/{}#001.pkl'.format(variant['warm_start'],
        #                                                                   variant['patient_name'].split('#')[0]))
        #     else:
        #         print('falling back on default')
        #         param_dict = joblib.load('/data/dir/{}/full.pkl'.format(variant['warm_start']))
        #     qf.load_state_dict(param_dict['qf'])
        #     vf.load_state_dict(param_dict['vf'])
        #     policy.load_state_dict(param_dict['policy'])
        #     if 'replay_buffer' in param_dict:
        #         replay_buffer = param_dict['replay_buffer']
        if variant['warm_start'] is not None:
            # use cache_itr params of the best itr for the warm start:
            try:
                print('WARM START')
                file_list= glob.glob(os.path.join(variant['warm_start'], '*best_itr=*.pkl'))
                # print('FILE LIST:{}'.format(file_list))
                if file_list:
                    file_path = file_list[0]
                    with open(file_path, 'rb') as file:
                        best = joblib.load(file)
                        #print("Hier wird noch gepfuscht und best manuell auf 'fl_03' gesetzt!!!!!!!!!!!!!!!!!!!!")
                        # best='10'
                # else get_best_itr ???
                    print('{}/cache_itr_{}.pkl'.format(variant['warm_start'], best))
                    param_dict = joblib.load('{}/cache_itr_{}.pkl'.format(variant['warm_start'], best))  # start with the params of the last epoch of the previous run
                    #param_dict = joblib.load('{}/optim_itr_{}.pkl'.format(variant['warm_start'], best))  # start with the params of the last epoch of the previous run
                else:
                    print('NO BEST ITR FILE')
                   # param_dict = joblib.load('{}/cache_itr_1.pkl'.format(variant['warm_start']))
                qf.load_state_dict(param_dict['qf'])
                vf.load_state_dict(param_dict['vf'])
                policy.load_state_dict(param_dict['policy'])

                # print('Print Policy:')
                # print(policy)
                # print('Print Policy param dict:')
                # print(param_dict['policy'])


                if 'replay_buffer' in param_dict:
                    replay_buffer = param_dict['replay_buffer']
            except:
                print('NO CACHE FILE')
                param_dict = joblib.load('{}/params.pkl'.format(variant['warm_start']))  # start with the params of the last epoch of the previous run
                qf= param_dict['qf']
                vf = param_dict['vf']
                policy = param_dict['policy']
                # replay_buffer = param_dict['replay_buffer'] # KeyError, do we need that?

        algorithm = SoftActorCritic(
            env=env,
            policy=policy,
            qf=qf,
            vf=vf,
            loss_criterion=variant['loss_function'],
            replay_buffer=replay_buffer,
            use_wandb=variant["use_wandb"],
            **variant['algo_params']
        )
    # elif variant['model_type'] == 'sac2':
    else:
        raise ValueError('No proper model type given: {}'.format(variant['model_type']))

    algorithm.to(variant['device'])
    algorithm.train()

    print('final simulations')
    simulation(variant, itr="best")        # todo: use min!!!!!!!!!!!!!!!!!



def simulation (variant, itr='best', use_min=True, infix=None, model_dir=None, progress_seed=None, precision=False):
    """

    :param variant: param dict
    :type variant: dict
    :param itr: which iteration/epochs model is used for simulation
    :type itr: 'best', 'final', 'use_min', int
    :param use_min:
    :type use_min: bool
    :param infix: addition to sim output file name
    :type infix:
    :param model_dir: from where to load the model, if None us log_dir from variant
    :type model_dir: string
    :param progress_seed:
    :type progress_seed:
    :return:
    :rtype:
    """

    # todo: use_min is variant['use_min']

    if model_dir is None:
        model_dir=variant['log_dir'] # from where to load th model

    # SELECT SIM_ITR (which epoch iteration to simulate):
    try: # load already saved iteration number
        sim_itr = joblib.load(glob.glob(os.path.join(model_dir, '*{}_itr=*.pkl'.format(itr)))[0])
    except:
        if isinstance(itr, int):
            sim_itr = itr
        elif itr=='best':
            best_itr = get_best_itr(model_dir, seed=progress_seed, use_min=use_min)
            print(f'Best iteration is: {best_itr}')
            joblib.dump(best_itr, '{}/{}_itr={}.pkl'.format(model_dir,itr, best_itr))  # save nr of best_itr in file
            sim_itr = best_itr
        # elif itr=='double_best':
        #     best_itrs = get_n_best_itrs(model_dir, seed=progress_seed, use_min=use_min)
        #     print(f'Best iteration is: {best_itrs}')
        #
        #     # TODO: second validation phase for the best_itrs
        #
        #     joblib.dump(best_itrs, '{}/{}_itr={}.pkl'.format(model_dir,itr, best_itrs[1]))  # save nr of best_itr in file
        #     sim_itr = best_itrs[1]
        elif itr == 'use_min':
            best_itr = get_best_itr(model_dir, seed=progress_seed, use_min=use_min)
            print(f'Best use_min {use_min} iteration: {best_itr}')
            joblib.dump(best_itr,'{}/{}_{}_itr={}.pkl'.format(model_dir, itr, use_min, best_itr))  # save nr ...itr in file
            sim_itr = best_itr
        elif itr == 'final': # option for final_itr in final_sac
            filename_pattern = 'cache_itr_{}.pkl'
            max_itr = float('-inf')  # Initialize with negative infinity
            for filename in os.listdir(model_dir):
                match = re.match(filename_pattern.format(r'(\d+)'), filename)
                if match:
                    current_itr = int(match.group(1))
                    max_itr = max(max_itr, current_itr)
            sim_itr = max_itr if max_itr != float('-inf') else None
            if sim_itr is not None:
                print(f"Final iteration is: {sim_itr}")
            else:
                print("No final iteration number found")
        # elif itr == 'float16': # option for final_itr in final_sac
        #     # best_itr = get_best_itr(model_dir, seed=progress_seed, use_min=use_min)
        #     # print('best iteration is:')
        #     # print(best_itr)
        #     # joblib.dump(best_itr, '{}/{}_itr={}.pkl'.format(model_dir, itr, best_itr))  # save nr of best_itr in file
        #     sim_itr = 249
        #     precision=True
        elif itr=='fl':
            print('use fl file')
            # joblib.dump(best_itr,
            #             '{}/{}_{}_itr={}.pkl'.format(model_dir, itr, use_min, best_itr))  # save nr ...itr in file
            sim_itr = 'fl'
        else:
            print('no proper iteration for simulation given')
            return -1
    print('Simulate iteration {}'.format(sim_itr))

    # save name
    if infix is not None:
        suffix='{}_{}'.format(infix, itr)
    else:
        suffix = itr

    list_recommendedMeals=[]
    for submod in range(variant['num_eval_runs']):
        hist, recommendedMeals = simulate_policy(variant, sim_itr=sim_itr, sim_seed_submod=submod, model_dir=model_dir, precision=precision)
        list_recommendedMeals.append(recommendedMeals)
        if submod == 0:
            # some backwards compatibility
            joblib.dump(hist, '{}/simulate_{}.pkl'.format(variant['log_dir'], suffix))
        joblib.dump(hist, '{}/simulate_{}_{}.pkl'.format(variant['log_dir'], suffix, submod))  # todo: continue counting, dont overwirte the existig files
    # save all number of intaken recommended meals of all run simulations in on file # todo: find better solution
    joblib.dump(list_recommendedMeals, '{}/recommendations_in_simulate_{}.pkl'.format(variant['log_dir'], suffix))

    # new file for every run of simulations:
    # with open('{}/recommendations_in_simulate_{}.csv'.format(variant['log_dir'], suffix), w, newline='') as csvfile:
    # add values to the file:
    with open('{}/recommendations_in_simulate.csv'.format(variant['log_dir']), 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(list_recommendedMeals)

def get_best_itr(model_dir, max=None, seed=None, use_min=True):
    """
    Get the best iteration of a run, based on the progress.csv file.
        # Arguments
            variant: The variant dict, containing the log_dir key
            max: The maximum iteration to consider
            seed: The seed of the run
            use_min: for safety constraints, min BG level that is allowed to appear in the the best itr
        # Returns
            The best iteration, or -1 if the run has not been completed
    """

    # todo: currently always loading up run that minimizes risk, could optimize for other_old things
    # todo: include number of intaken recommendation in the selection

    try:
        if seed is None:
            progress = pd.read_csv('{}/progress.csv'.format(model_dir))
        else:
            progress = pd.read_csv('{}/progress_seed{}.csv'.format(model_dir, seed))
    except pd.errors.EmptyDataError as e:
        return -1

    # filter files eval_itr_{}.pkl files in model_dir:
    files = os.listdir(model_dir) # list of filenames in this directory
    files = list(filter(lambda x: 'itr_' in x, files)) # filter for all files with "itr_" in the name
    eval_itrs = list(filter(lambda x: 'eval' in x, files)) # filter for all files with "eval" in the name

    # extracts iteration numbers from the filenames
    if len(eval_itrs) > 0:
        # new eval strat, should have eval_itr for each iteration
        cached_itrs = sorted(list(map(lambda x: int(x.split('.')[0].split('_')[2]), eval_itrs))) #iteration numbers
    else:
        # old method not used anymore, should only have itr_x.pkl
        cached_itrs = sorted(list(map(lambda x: int(x.split('.')[0].split('_')[1]), files)))
    cached_itrs = list(filter(lambda x: x >= 0 and x <= list(progress.index)[-1], cached_itrs))# filter operation: x in valid range
    if max is not None:
        cached_itrs = list(filter(lambda x: x < max, cached_itrs))

    pcache = progress.iloc[np.array(cached_itrs)] # new data frame, indexing rows of progress

    if not len(eval_itrs)-1==len(pcache):
        print('progress.csv might be too long')
        print(f'eval {len(eval_itrs)}  and progress {len(pcache)}')
    else:
        print('length of progress.csv and number of cache files fit')


    # first, restrict search to entries that maximize length alive
    pcache_filter = pcache[pcache['GLen'] == pcache['GLen'].max()] # filter for GLen maximal
    # pcache_filter = pcache

    # second, try to enforce some safety constraints - filter for itr with MinBG at least min_levl
    if 'MinBG' in pcache_filter and use_min is not None:
        print('Using Min {}'.format(use_min))
        if use_min is True:
            min_lvl = 30
        else:
            min_lvl = use_min
        print(f'min level: {min_lvl}')
        try:
            # pcache_filter['MinBG'] = pd.to_numeric(pcache_filter['MinBG'], errors='coerce')
            max_minBG = pcache_filter['MinBG'].max()
            print('Maximum MinBG (this should be a number): {}'.format(max_minBG))
            if max_minBG < min_lvl:
                min_lvl = pcache_filter['MinBG'].max() * 0.9
        except:
            print('exception in get best iter:')
            print(min_lvl, type(min_lvl), pcache_filter['MinBG'].max())

        pcache_filter = pcache_filter[pcache_filter['MinBG'] >= min_lvl]

    # third, choose most performant policy
    # pcache_filter['Test Rewards Mean'] = pd.to_numeric(pcache_filter['Test Rewards Mean'], errors='coerce')
    best_itr = pcache_filter['Test Rewards Mean'].idxmax() #determines the iteration with the highest test rewards mean
    print('Best Itr: {}/{}'.format(best_itr, len(progress['Test Rewards Mean'])))
    return best_itr


# def get_n_best_itrs(model_dir, max=None, seed=None, use_min=True, n=10):
#     """
#
#     """
#
#     # load progress.csv the file with results from the eval runs
#     try:
#         progress = pd.read_csv('{}/progress.csv'.format(model_dir))
#     except pd.errors.EmptyDataError as e:
#         return -1
#
#     # get eval_itr files:
#     files = os.listdir(model_dir)  # list of filenames in this directory ?
#     files = list(filter(lambda x: 'itr_' in x, files))  # filter for all files with "itr_" in the name
#     eval_itrs = list(filter(lambda x: 'eval' in x, files))  # filter for all files with "eval" in the name
#
#     # itr numbers
#     cached_itrs = sorted(list(map(lambda x: int(x.split('.')[0].split('_')[2]), eval_itrs)))  # iteration numbers
#     cached_itrs = list(
#         filter(lambda x: x >= 0 and x <= list(progress.index)[-1], cached_itrs))  # filter operation: x in valid range
#     if max is not None:
#         cached_itrs = list(filter(lambda x: x < max, cached_itrs))
#
#     pcache = progress.iloc[np.array(cached_itrs)]  # new data frame, indexing rows of progress
#
#     # first, restrict search to entries that maximize length alive
#     pcache_filter = pcache[pcache['GLen'] == pcache['GLen'].max()]  # filter for GLen maximal
#
#     # second, try to enforce some safety constraints - filter for itr with MinBG at least min_levl
#     if 'MinBG' in pcache_filter and use_min is not None:
#         print('Using Min {}'.format(use_min))
#         if use_min is True:
#             min_lvl = 30
#         else:
#             min_lvl = use_min
#         print(min_lvl)
#         try:
#             print(pcache_filter['MinBG'].max())
#             if pcache_filter['MinBG'].max() < min_lvl:
#                 min_lvl = pcache_filter['MinBG'].max() * 0.9
#         except:
#             print('exception in get best iter:')
#             print(min_lvl, type(min_lvl), pcache_filter['MinBG'].max())
#         pcache_filter = pcache_filter[pcache_filter['MinBG'] >= min_lvl]
#
#     # third, choose most performant policy
#     best_n_itrs = pcache_filter.nlargest(10, 'Test Rewards Mean').index.tolist()
#
#     print('Best Itrs: {}'.format(best_n_itrs))
#     return best_n_itrs






def simulate_policy(variant, model_dir=None, sim_itr=None, save_q=False, cpu_only=False, gpu_remap=None, new_eval=True,
                     sim_seed_submod=0, lab=False, precision=False):
    """
    load data from an eval iteration pkl file
    creat env
    simulate for n_sim_days with loaded policy
    :param variant: all params of the run
    :type variant: dict
    :param sim_itr: eval itr from which the model is loaded for the simulation (usually this is the best itr in model_directory)
    :type sim_itr: integer
    :param save_q:
    :type save_q:
    :param cpu_only:
    :type cpu_only:
    :param gpu_remap:
    :type gpu_remap:
    :param new_eval:
    :type new_eval:
    :param sim_seed_submod: added to the seed when creating env to make the simulations different
    :type sim_seed_submod: integer
    :param lab:
    :type lab:
    :return: histories including BG, CGM, CHO, insulin, Risk
    :rtype: DataFrame
    """


    if model_dir is None:
        model_dir=variant['log_dir'] # from where to load th model

    if new_eval:
        prefix = 'eval_'
    else:
        prefix = ''

    reward_fun = reward_name_to_function(variant['reward_fun'])
    env = create_DeepSACT1DEnv(reward_fun, variant,
                               seeds={'numpy': variant['base_seed'] + variant['sim_seed_mod'] + sim_seed_submod,
                                      'sensor': variant['base_seed'] + variant['sim_seed_mod'] + sim_seed_submod,
                                      'scenario': variant['base_seed'] + variant['sim_seed_mod'] + sim_seed_submod,
                                      'patient': variant['base_seed'] + variant['sim_seed_mod'] + sim_seed_submod})

    if precision is True: # sim_itr not None
        """
        PRECISION
        Load the network models with float16
        
        
        TODO: allow different precisions, and create a eval_float16_itr_best files, if not existing yet
        """
        print('Low Precision (float16)')

        # Load the original parameters
        original_params = joblib.load('{}/{}_itr_{}.pkl'.format(model_dir, 'cache', sim_itr))

        # Function to convert a dictionary of parameters to float16
        def convert_to_float16(params_dict):
            float16_dict = {}
            for param_name, param_tensor in params_dict.items():
                float16_dict[param_name] = param_tensor.to(torch.float16)
            return float16_dict

        # Create a shallow copy of the original_params dictionary
        new_params = original_params.copy()

        # Convert specific entries to float16 precision
        new_params['policy'] = convert_to_float16(original_params['policy'])
        #new_params['qf'] = convert_to_float16(original_params['qf'])
        #new_params['vf'] = convert_to_float16(original_params['vf'])
        #new_params['target_vf'] = convert_to_float16(original_params['target_vf'])

        obs_dim = env.observation_space.shape  # N x number of samples in the observation space (N is number of channels, by default at least 2 (bg & insulin)
        action_dim = int(np.prod(env.action_space.shape))

        policy = GRUTanhGaussianPolicy(
            obs_dim=obs_dim,
            action_dim=action_dim,
            device=variant['device'],
            hidden_size=variant['rnn_size'],
            num_layers=variant['rnn_layers'],
            dilation=variant['dilation']
        )

        policy.load_state_dict(new_params['policy'])

        eval_policy = MakeDeterministic(policy)

        #data= joblib.load('{}/{}float16_itr_{}.pkl'.format(model_dir, prefix, sim_itr))

        data=eval_policy
        """
        END PRECISION
        """

    elif sim_itr is None:
        data = joblib.load('{}/{}params.pkl'.format(model_dir, prefix))
    else:
        print('Loading {}'.format(sim_itr))
        data = joblib.load('{}/{}itr_{}.pkl'.format(model_dir, prefix, sim_itr))
    if new_eval:
        mdl = data
    else:
        mdl = data['eval_policy']
    #reward_fun = reward_name_to_function(variant['reward_fun'])
    if cpu_only:
        run_device = 'cpu'
    elif gpu_remap is not None and variant['device'] in gpu_remap:
        run_device = gpu_remap[variant['device']]
    else:
        run_device = variant['device']
    print(run_device)


    if variant['model_type'] == 'sac' or variant['model_type'] == 'sac2':
        mdl.stochastic_policy.device = run_device
        mdl.stochastic_policy = mdl.stochastic_policy.to(run_device)
        mdl.stochastic_policy.eval()
        if mdl.stochastic_policy.features is not None:
            mdl.stochastic_policy.features.device = run_device
            mdl.stochastic_policy.features = mdl.stochastic_policy.features.to(run_device)
            mdl.stochastic_policy.features.eval()
        # reward_fun = reward_name_to_function(variant['reward_fun'])
        # env = create_DeepSACT1DEnv(reward_fun,variant,
        #                            seeds={'numpy': variant['base_seed'] + variant['sim_seed_mod'] + sim_seed_submod,
        #                            'sensor': variant['base_seed'] + variant['sim_seed_mod'] + sim_seed_submod,
        #                            'scenario': variant['base_seed'] + variant['sim_seed_mod'] + sim_seed_submod,
        #                            'patient': variant['base_seed'] + variant['sim_seed_mod'] + sim_seed_submod})
    else:
        raise ValueError('No proper model type given: {}'.format(variant['model_type']))

    if lab:
        return mdl, env
    q_save = []
    for _ in tqdm(range(variant['n_sim_days']*288)):
        if save_q:
            if variant['rnn']:  # TODO: not sure about this (comment from RL4BG)
                input = torch.tensor(env.get_state(variant['norm']), device=run_device).float()[:, None]
            else:
                input = torch.tensor(env.get_state(variant['norm']), device=run_device).float()[None, :]
            q = mdl.qf(input).detach().cpu().numpy()
            q_save.append(q)
        try:
            a, _ = mdl.get_action(env.get_state(variant['norm']))
        except:
            mdl.stochastic_policy = mdl.stochastic_policy.to(run_device)
            raise ValueError(mdl.stochastic_policy.features.device, run_device,
                             mdl.stochastic_policy.last_fc.weight.device,
                             mdl.stochastic_policy.last_fc_log_std.weight.device)
        if variant['model_type'] == 'sac' or variant['model_type'] == 'sac2':
            a = a.item()
        env.step(action=a)
    if save_q: # in evaluation ?
        q_save = np.concatenate(q_save)
        adv_save = q_save - np.max(q_save, axis=1)[:, None]
        return env.env.show_history(), q_save, adv_save
    else: # in simulation ?
        hist=env.env.show_history()
        recommendedMeals = env.get_num_of_recommendations()[0] # just a number not a history
        print("Number of intaken recommended meals in the {} day simulation:{}".format(variant['n_sim_days'],recommendedMeals))

        return hist, recommendedMeals

# finish_sac(...) is replaced by the rlkit_run_final_simulation file

