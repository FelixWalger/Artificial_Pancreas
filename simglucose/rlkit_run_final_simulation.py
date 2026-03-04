import os
from collections import OrderedDict
import itertools
import time
import torch
from torch import nn
from datetime import timedelta
from rl.rlkit_platform import simulation
# from training import experiments

from rlkit.torch.bg_pred_models import LSTMMany2Many, BiLSTMMany2Many
import yaml
import random
import wandb
import argparse

import json


"""""
script for running final simulation for an existing model 

load most of the variant parameter from the exiting run
"""


def create_new_log_dir(old_log_dir, sim_patient):
    # Split the old path into components
    path_components = old_log_dir.split(os.path.sep)

    # Get the old folder name
    old_folder_name = path_components[-1]

    if sim_patient is not None:
        new_folder_name=old_folder_name+'sim'+sim_patient
    else:
        new_folder_name=old_folder_name

    # Replace the last component with the new folder name
    path_components[-1] = new_folder_name

    # Join the components back into a path
    new_log_dir = os.path.join(*path_components)

    return new_log_dir

def run_final_simulation(sim_init, finish_itr ='best', finish_name=None, seed=None, patient=None, variant=None):
    """

    :param sim_init: log directory of the model that should be used for the simulation
    :type sim_init: string
    :param finish_itr: which model to use from the finish_init directory 'best', 'use_min', 'final' or iteration number
    :param seed: random seed
    :type seed: int
    :param patient: person that should be simulated
    :type patient:
    :param variant: variant dictonary, if None the variant of the sim_init is used
    :type variant:
    :return:
    :rtype:
    """
    t_start = time.time()

    finish_init = sim_init  # load model directory

    if finish_name is None and finish_itr=='best':
        # Appendix to rollout save file for a finish run # infix
        finish_name = 'seed{}'.format(seed, patient)

    if seed is None:
        seed = random.randint(300, 1000)


    # Copy variant and change
    if variant is not None: #variant is given
        print('variant is given to run_final_simulation')
        if patient is None:
            patient= variant['patient_name']
    else: #variant is loaded from finish_init
        
        with open('{}/variant.json'.format(finish_init), 'r') as f:
            variant_old = json.load(f)
        #variant_old['bg_model_params'] = bg_model_params

        variant = variant_old

        # replace some of the loaded variants parameter
        variant['num_eval_runs'] = 50
        variant['n_sim_days']= 10 #10
        variant['use_min'] = 30 # us here new anyway

        #variant['warm_start'] = finish_init # from where to load  # needed?
        variant['base_seed'] = seed
        variant['algo_params']['device']='cuda'
        variant['device']='cuda'

        variant['recommend_glucose'] = 'off'
        variant['low_bound'] = 70
        # variant['recommend_glucose_penalty'] = 100 # not needed for simulations !
        variant['recommend_amount'] = 15


        if patient is None:
            patient = variant['patient_name']

        # eh schon
        # if variant['patient_name'] == patient:  # simuliere selben Patienten wie im trainings_model
        #     log_dir=finish_init #=variant['log_dir']


    # für simulationen mit anderen patienten wird eine neue log_dir verwendet
    if not variant['patient_name'] == patient: # simuliere für anderen patienten als Training
        variant['patient_name'] = patient
        variant['log_dir']=create_new_log_dir(finish_init, patient)


    os.makedirs(variant['log_dir'], exist_ok=True)




    #use_bg_prediction we need again, because it is not saved in "variant.json"
    #(this could be fixed at some point)
    # use_bg_prediction = False:
    bg_model_params = {"pred_model": None,
                       "pred_horizon": 0,
                       "x_scaler_path": None,
                       "y_scaler_path": None
                       }
    variant['bg_model_params'] = bg_model_params


    # Appendix to rollout save file for a finish run # infix
    # finish_name = 'seed{}'.format(seed, patient)


    # ====================================

    print('Using {} iterations model from finish-init {} for {} simulations'.format(finish_itr, finish_init, finish_name))


    # save variant dict
    if finish_name is not None:
        full_path = os.path.join(variant['log_dir'], '{}_{}_{}'.format(finish_name,finish_itr,patient))
    else:
        full_path = os.path.join(variant['log_dir'], finish_itr + '_' + patient)
    with open(full_path, 'w') as file:
        json.dump(variant, file)

    simulation(variant, itr=finish_itr, use_min=variant['use_min'], infix=finish_name, model_dir=finish_init, precision=False)

    print('Finished Simulation')
    print('Total Time:', timedelta(seconds=time.time()-t_start))





if __name__ == '__main__':
    seed = 500

    # precision


    patient='adult#0{}'.format(10)
    run_final_simulation(
        '../simglucose/output/default_clarke_allAdults/default_clarke_allAdults;seed=141;person={};'.format(patient),
        finish_itr=99,
        finish_name='itr',
        seed=seed,
        patient=patient)

    patient = 'adult#00{}'.format(9)
    run_final_simulation(
        '../simglucose/output/default_clarke_allAdults/default_clarke_allAdults;seed=141;person={};'.format(patient),
        finish_itr=99,
        finish_name='itr',
        seed=seed,
        patient=patient)

    # for i in range(1,9):
    #     patient='adult#00{}'.format(i)
    #     run_final_simulation(
    #         '../simglucose/output/default_clarke_allAdults/default_clarke_allAdults;seed=141;person={};'.format(patient),
    #         finish_itr=99,
    #         finish_name='itr',
    #         seed=seed,
    #         patient=patient)


    # run_final_simulation(
    #     '../simglucose/output/default_clarke_allAdults/default_clarke_allAdults;seed=141;person=adult#009;',
    #     finish_itr='best',
    #     finish_name='float16',
    #     seed=seed,
    #     patient='adult#009')

    # run_final_simulation(
    #     sim_init = '../simglucose/output/transfer_run_fl_test/transfer_run_fl_test;seed=2257;person=adult#001;',
    #     finish_itr='best',
    #     finish_name='',
    #     seed=seed,
    #     patient='adult#001')

    # run_final_simulation(
    #         sim_init = '../simglucose/output/default_clarke_allAdults/default_clarke_allAdults;seed=141;person=adult#008;',
    #         finish_itr='double_best',
    #         finish_name='',
    #         seed=seed,
    #         patient='adult#008')