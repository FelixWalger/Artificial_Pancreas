# This script should be run from the upper simglucose folder.
# This script enables parrallel Federated learnings with an (theoretically) unlimited number of clients. 
#The script task care on the start of the trainig for esch client and has an interface to 
# rlkit_run.py to call thhe main function there with the right arguments. 
#The script then also enables the aggregation of the models after each iteration and takes care on the transfer and on goiuing training of the clients.
# This scrit is using Mutlithreading and Multiprocessing to enable the parrallelization; be aware on the file-path structure! 

import subprocess
import datetime
import random
import os
import pandas as pd
import pickle
import torch
import joblib
import glob
from collections import OrderedDict
import datetime
import numpy as np
import re
import time
import concurrent.futures
import multiprocessing

# def call_run_rlkit2 is first for multiprocessing
def call_run_rlkit2(patient_arg, transfer_run, num_epochs, base_name, seed, transfer_init_arg=None):
    print(f"Call for patient {patient_arg}")
    if transfer_init_arg is None or transfer_run == "False":
        print(f"Call for patient {patient_arg}; NO transfer")

        transfer_run = "FALSE"
        command = ['python', 'rlkit_run.py', '--patient', patient_arg, '--transfer_run', transfer_run, '--num_epochs', str(num_epochs), '--base_name', base_name, '--seed_number', str(seed)]    
    elif transfer_run == "True" and transfer_init_arg is not None:
        print(f"Call for patient {patient_arg}; WITH transfer")
        command = ['python', 'rlkit_run.py', '--patient', patient_arg,'--transfer_init', transfer_init_arg, '--transfer_run', transfer_run, '--num_epochs', str(num_epochs), '--base_name', base_name, '--seed_number', str(seed)]
    else:
        raise ValueError("Invalid arguments")
    
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return process

# second try (also including run_rlkit_for_patient)
def call_run_rlkit(patient_arg, transfer_run, num_epochs, base_name, seed, transfer_init_arg=None):
    print(f"Call for patient {patient_arg}")
    if transfer_init_arg is None or transfer_run == "False":
        print(f"Call for patient {patient_arg}; NO transfer")
        transfer_run = "FALSE"
        command = ['python', 'rlkit_run.py', '--patient', patient_arg, '--transfer_run', transfer_run, '--num_epochs', str(num_epochs), '--base_name', base_name, '--seed_number', str(seed)]
    elif transfer_run == "True" and transfer_init_arg is not None:
        print(f"Call for patient {patient_arg}; WITH transfer")
        command = ['python', 'rlkit_run.py', '--patient', patient_arg, '--transfer_init', transfer_init_arg, '--transfer_run', transfer_run, '--num_epochs', str(num_epochs), '--base_name', base_name, '--seed_number', str(seed)]
    else:
        raise ValueError("Invalid arguments")

    process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return process

def run_rlkit_for_patient(args):
    return call_run_rlkit(*args)

def aggregation(patients, num_epochs, base_name, base_name_transfer, seed, round):
    recostumizing = False

    a_f = 0.95  # Set the aggregation factor between 0 and 1

    model_weights_policy = {}
    model_weights_qf1 = {}
    model_weights_vf = {}
    model_weights_tragetvf = {}
    model_weights_alpha = {}
    dict_identifiers = list()

    for patient_arg in patients:
        #Basic path name for every patient, where files of training should be available at the and of an trainigs-iteration. 
        path_name = f'../simglucose/output/{base_name}/seed={seed};person={patient_arg}'

        print(path_name)

        #FIND THE LAST TRAINED EPOCH OF EACH CLIENT

        current_directory = os.getcwd()
        print(current_directory)

        if os.path.exists(path_name):
            print("Path exists")
        else:
            print("Path does not exist")


        print(str(glob.glob(os.path.join(path_name, 'cache_itr_*.pkl'))))
        file_list = glob.glob(os.path.join(path_name, 'cache_itr_*.pkl'))
        highest_number = -1
        highest_file = None

        for file_path in file_list:
            match = re.search(r'cache_itr_(\d+)\.pkl', file_path)
            if match:
                number = int(match.group(1))
                if number > highest_number:
                    highest_number = number
                    highest_file = file_path

        if highest_file:
            with open(highest_file, 'rb') as file:
                high = joblib.load(file)
            param_dict = joblib.load('{}/cache_itr_{}.pkl'.format(path_name, high))
            #param_dict = joblib.load('{}/optim_itr_{}.pkl'.format(file_name, best))
            #print(param_dict.keys())
            #print('param_dict for warm start loaded with cache itr {}'.format(best))
        else:
            param_dict = joblib.load('{}/cache_itr_1.pkl'.format(path_name))

        # LOAD THE TENSORS OF THE MODELS (NOTE: EACH MODEL HAS MULTIPLE TENSORS)    
            
        # Possible Place  to implement an aggregation policy for paticipation of different clients    
        # func = aggregation_policy(param_dict, round, epoch_total)
        # if func == "False"/"True":    
            
        print(param_dict.keys())
        model_weights_policy[patient_arg] = param_dict['policy']
        model_weights_qf1[patient_arg] = param_dict['qf']
        model_weights_vf[patient_arg] = param_dict['vf']
        model_weights_tragetvf[patient_arg] = param_dict['target_vf']
        try:
            model_weights_alpha[patient_arg] = param_dict['alpha']
        except:
            print("No alpha")    

    # CHECK THE TENSORS OF THE MODELS (THIS IS AN EVALUATION FOR THE CORRECT FUNCTIONING OF THE CODE ABOUVE)
    l=0
    for model_dict in [model_weights_policy, model_weights_qf1, model_weights_vf, model_weights_tragetvf]:
        print(str(l))
        l +=1
        dict_identifiers = model_dict.keys()
        print(str(dict_identifiers))
        first_key = next(iter(model_dict.keys()))

        print(first_key)
        #secondary_keys = model_dict[first_key].keys()
        for dicti_name, dicti in model_dict.items():
            print("Shape of {}: {}".format(dicti_name, len(dicti)))
            for tensor_name in dicti.keys():
                print("Tensor name: {}".format(tensor_name))

    averaged_tensors = [OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()]


    # AVAGRGING THE MODELS
    # First patient is needed to get the tensor names in the differnet networks
    first_patient = patients[0]
    # l is a counter for the different networks. Instead of the names (model_weights_policy, model_weights_qf1, model_weights_vf, model_weights_tragetvf), numbers within the range of l are used. l is consistent used for this purpos
    l = 0

    for model_dict in [model_weights_policy, model_weights_qf1, model_weights_vf, model_weights_tragetvf]:

        tensor_names = model_dict[first_patient].keys()
        for tensor_name in tensor_names:
            tensor_list = []
            for patient_arg in patients:
                
                print("Tensor name: {}".format(tensor_name))
                tensor_list.append(model_dict[patient_arg][tensor_name])

            averaged_tensors[l][tensor_name] = torch.mean(torch.stack(tensor_list), dim=0)
        

        l += 1

    # RE-COSTUMIZING THE MODELS BASED ON THE AVAERGING     
    # a_f is the aggregation factor between 0 and 1 and needs tuning    

    l = 0
    #Possible a_f scheduling (No function implemented for this yet)
    # a_f = func(a_f, round, epoch_total)
    for model_dict in [model_weights_policy, model_weights_qf1, model_weights_vf, model_weights_tragetvf]:

        tensor_names = model_dict[first_patient].keys()
        for tensor_name in tensor_names:
            tensor_list = []
            for patient_arg in patients:
                
                print("Tensor name: {}".format(tensor_name))
                if recostumizing:
                    model_dict[patient_arg][tensor_name] = a_f * model_dict[patient_arg][tensor_name]+ (1 - a_f) * averaged_tensors[l][tensor_name]
                else:
                    model_dict[patient_arg][tensor_name] = averaged_tensors[l][tensor_name]
                
        l += 1
                
    #WRITE BACK THE MODELS TO THE CLIENTS            
    # Saving the models
    for patient_arg in patients:
        transfer_init_arg = f'../simglucose/output/{base_name_transfer}/seed={seed};person={patient_arg}'
                    
        qf_cache = model_weights_qf1[patient_arg]
        vf_cache = model_weights_vf[patient_arg]
        target_vf_cache = model_weights_tragetvf[patient_arg]

        alpha_cache = model_weights_alpha[patient_arg]
        policy_cache = model_weights_policy[patient_arg]
        cache_file_name = os.path.join(transfer_init_arg, f'cache_itr_{round}.pkl')
        joblib.dump({'policy': policy_cache, 'qf': qf_cache, 'vf': vf_cache, 'target_vf': target_vf_cache,
                            'alpha': alpha_cache},
            cache_file_name)
        file_path = transfer_init_arg + f"best_itr={round}.pkl"

        # Create the content
        content = round

        # Save the content to the file
        with open(file_path, "wb") as file:
            pickle.dump(content, file)
                    


            

if __name__ == "__main__":
    #Open to modification in parameters
    patients = [f"adult#{str(i).zfill(3)}" for i in range(1, 11)]
    #patients = ["adult#001"]
    num_epochs = 1 #Number of epochs per client in one iteration
    numer_of_client_itertaions = 2  #Number of iterations through all choosen clients

    # Better dont touch if it should be running
    transfer_run = "False"

    num_epochs_all = 0
    now = datetime.datetime.now()
    formatted_date = now.strftime("%Y-%m-%d-%H:%M:%S")
    base_name_first_part = formatted_date
    aggregation_availability = "False"

    k =0
    #base_name_transfer: Path name where the aggregated and avaergared models should be saved in order to be used for the next iteration. 
    base_name_transfer = f"{base_name_first_part}/Transfer-{str((k))}iteration"
    seed_before = random.randint(0, 3000)

    # Run the rest of the patients
    for _ in range(numer_of_client_itertaions):
        processes = []

        #Possible epoch scheduling (No function implemented for this yet)
        # epoch = func(epoch, current_i'th-itertaion, epoch_total)
        
        base_name_second_part = f"FL-{num_epochs_all}epochs"
        #base_name: Basic path name for every patient, where files of training should be available at the and of an trainigs-iteration. 
        base_name = f"{base_name_first_part}/{base_name_second_part}"
        seed = random.randint(0, 3000)

        #CAll of multiprocess for first try
        """ 
            for patient_arg in patients:
                
                transfer_init_arg = f'../simglucose/output/{base_name_transfer}/seed={seed};person={patient_arg}'
                
                process = call_run_rlkit2(patient_arg, transfer_run, num_epochs, base_name, seed, transfer_init_arg)
                processes.append(process)
                print(f"Running patient {patient_arg}")

                
                

            # Wait for all processes to finish
            for process in processes:
                process.wait()

            # Collect output if needed
            for process in processes:
                stdout, stderr = process.communicate()
                print(f"Process output: {stdout.decode()}")
                print(f"Process errors: {stderr.decode()}")
            """

        # Create a list of arguments for each patient
        patient_args_list = [(patient_arg, transfer_run, num_epochs, base_name, seed, f'../simglucose/output/{base_name_transfer}/seed={seed_before};person={patient_arg}') for patient_arg in patients]

        with multiprocessing.Pool() as pool:
            results = pool.map(run_rlkit_for_patient, patient_args_list)

            # Collect output if needed
            for result, patient_arg in zip(results, patients):
                stdout, stderr = result.stdout, result.stderr
                print(f"Process output for patient {patient_arg}: {stdout}")
                print(f"Process errors for patient {patient_arg}: {stderr}")

        # Aggregate the models
        k += 1
        base_name_transfer = f"{base_name_first_part}/Transfer-{str((k))}iteration"

        aggregation(patients, num_epochs, base_name, base_name_transfer, seed, k)    
        num_epochs_all += num_epochs

        seed_before = seed
        transfer_run = "True"    

        

