import subprocess
import datetime
import random
import pickle
import subprocess
import time
import os
import rlkit_run_final_simulation as rlfs
import multiprocessing
import wandb

def my_function():
    print("Calling my_function...")
    time.sleep(30)
    print("my_function completed.")

def singular_trainig(base_name_first_part, transfer_init_arg, num_tot_epochs, patient_arg, seed, additional_epochs=0, name_addition=""):
    now = datetime.datetime.now()
    base_name_second_part = "{additional_name}P2PoutJuly-{num_epochs_all}epochs-patient{patient}".format(additional_name=name_addition,num_epochs_all=num_tot_epochs, patient=patient_arg)
    base_name = base_name_first_part + "/" + base_name_second_part
    transfer_run = "True"
    num_epochs = 300-num_tot_epochs+additional_epochs
    print(f"Running singular training for patient {patient_arg} with {num_epochs} epochs, {num_tot_epochs} total epochs and {additional_epochs} additional epochs")
    #subprocess.run(['python', 'rlkit_run.py', '--patient', patient_arg, '--transfer_run', transfer_run, "--num_epochs", str(num_epochs), "--base_name", base_name, "--seed_number", str(seed)])
    command = ['python', 'rlkit_run.py', '--patient', patient_arg, '--transfer_init', transfer_init_arg, '--transfer_run', transfer_run,"--num_epochs", str(num_epochs), "--base_name", base_name, "--seed_number", str(seed)] 
    print(f"Running command: {command}")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"Process ID: {process.pid}")
    print(f"Process return code: {process.returncode}")
    stdout, stderr = process.communicate()
    print(f"Process output: {stdout.decode()}")
    print(f"Process errors: {stderr.decode()}")
    transfer_init_arg = '../simglucose/output/{}/seed={};person={};'.format(base_name, seed, patient_arg)
    finish_name = f"{patient_arg}_seed{seed}_numtot{num_tot_epochs}_singular"

    final_evaluation(patient_arg, transfer_init_arg, seed, finish_name, str((num_epochs)))


def final_evaluation(patient, dirc, seed, finish_name, finish_itr='final'):
    print(f"Running final evaluation for patient {patient} zezez")
    finish_itr = 'best'
    rlfs.run_final_simulation(
        dirc,
        finish_itr,
        finish_name,
        seed,
        patient)
    pass

if __name__ == "__main__":
    process = subprocess.Popen(['python', '-c', 'import sys; sys.path.append(".")\nfrom my_module import my_function\nmy_function()'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    process.wait()
    stdout, stderr = process.communicate()
    print(f"Process output: {stdout.decode()}")
    print(f"Process errors: {stderr.decode()}")

    #Open to modification in parameters
    num_epochs = 3 #Number of epochs per client in one iteration
    number_of_client_itertaions = 10
    iterations=0  #Number of iterations through all choosen clients
    num_additional_epochs = 0 #Number of additional epochs for the final training
    just_eval_process = True
    patients = []
    for i in range(1, 11):
        patient_num = str(i).zfill(3)
        patient_arg = f"adult#{patient_num}"
        patients.append(patient_arg)

    # Better dont touch if it should be running
    transfer_run = "False"
    
    num_epochs_all = num_epochs
    now = datetime.datetime.now()
    formatted_date = now.strftime("%Y-%m-%d-%H:%M:%S")
    base_name_first_part = formatted_date
    base_name_second_part = "P2P-{num_epochs_all}epochs".format(num_epochs_all=num_epochs_all)
    base_name = base_name_first_part + "/" + base_name_second_part
    seed = random.randint(0, 3000)
    patient_arg = patients[0]

    processes_list = []
    processes_arg = []

    if just_eval_process is False:

        #subprocess.run(['python', 'rlkit_run.py', '--patient', patient_arg, '--transfer_run', transfer_run, "--num_epochs", str(num_epochs), "--base_name", base_name, "--seed_number", str(seed)])
        command = ['python', 'rlkit_run.py', '--patient', patient_arg, '--transfer_run', transfer_run, '--num_epochs', str(num_epochs), '--base_name', base_name, '--seed_number', str(seed)]  

        print(f"Running command: {command}")
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Process ID: {process.pid}")
        
        print(f"Process return code: {process.returncode}")
        stdout, stderr = process.communicate()
        print(f"Process output: {stdout.decode()}")
        print(f"Process errors: {stderr.decode()}")

        transfer_init_arg = './output/{}/seed={};person={};'.format(base_name, seed, patient_arg)
        final_list = []
        first = True

        while iterations < number_of_client_itertaions:
            iterations = iterations + 1
            for patient_arg in patients:
                if first:
                    first = False
                    continue
                
                num_epochs_all = num_epochs_all + num_epochs
                #Creating best_itr file with last iterarion based on path of before iteration and patient
                file_path = transfer_init_arg + f"best_itr={(num_epochs-1)}.pkl"

                # Create the content
                content = (num_epochs-1)

                # Save the content to the file
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                with open(file_path, "wb") as file:
                    pickle.dump(content, file)
                seed = random.randint(0, 3000)

                transfer_run = "True"

                base_name_second_part = "P2P-{num_epochs_all}epochs".format(num_epochs_all=num_epochs_all)
                base_name = base_name_first_part + "/" + base_name_second_part

                process=subprocess.run(['python', 'rlkit_run.py', '--patient', patient_arg, '--transfer_init', transfer_init_arg, '--transfer_run', transfer_run,"--num_epochs", str(num_epochs), "--base_name", base_name, "--seed_number", str(seed)])
                transfer_init_arg = '../simglucose/output/{}/seed={};person={};'.format(base_name, seed, patient_arg)
                if iterations == number_of_client_itertaions:
                    args=(base_name_first_part, transfer_init_arg, (num_epochs_all), patient_arg, seed, num_additional_epochs, "Added")

                    processes_arg.append(args)
                    processes_list.append(singular_trainig)
                # Check if the process is still alive
                if process.returncode is None:
                    print("Process is still running")
                else:
                    print("Process is completed")

                if patient_arg == patients[7]:
                        # Define the subsequent processes to run sequentially

                    args=(base_name_first_part, transfer_init_arg, (num_epochs_all), patient_arg, seed, num_additional_epochs, "Added#008")
                    processes_list.append(singular_trainig)
                    processes_arg.append(args)

    
    
    # Final evaluations for each client
    process_list_simple = []
    process_list_added = []
    if just_eval_process is True:
        """ 
        transfer_init_arg = "../simglucose/output/2024-07-01-10:39:56/P2P-270epochs/seed=1709;person=adult#010;"
        base_name_first_part = "2024-07-01-10:39:56"

        num_epochs_all = 270
        num_additional_epochs = 90
    
        for patient_arg in patients:
            finish_name_simple = f"{patient_arg}_seed{seed}_finalP2P_simple"
            finish_name_added_rounds = f"Added"

            args=(base_name_first_part, transfer_init_arg, (num_epochs_all), patient_arg, seed, num_additional_epochs, finish_name_added_rounds)
            processes_list.append(singular_trainig)
            processes_arg.append(args)

            args=(patient_arg, transfer_init_arg, seed, finish_name_simple,'2')        
            processes_list.append(final_evaluation)
            processes_arg.append(args)     
        """
  
        transfer_init_arg = "../simglucose/output/2024-07-01-10:39:56/Added#008P2Pout-54epochs-patientadult#008/seed=660;person=adult#008;"
        patient_arg = "adult#008"
        seed = 660
        finish_name_simple = f"{patient_arg}_seed{seed}_added2_finalP2P_simple"



        
    
    # Run each subsequent process sequentially
    for task, args in zip(processes_list, processes_arg):
        p = multiprocessing.Process(target=task, args=args)
        p.start()
        p.join()  # Wait for the current process to finish before starting the next one
