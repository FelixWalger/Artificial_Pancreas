import os
from collections import OrderedDict
import itertools
import time
import torch
from torch import nn
from datetime import timedelta
from rl.rlkit_platform import run_em_sac
import rlkit_run_final_simulation as rlfs
# from training import experiments

from rlkit.torch.bg_pred_models import LSTMMany2Many, BiLSTMMany2Many
import yaml
import random
import wandb
import argparse
import random


"""""
Version of rlkit_run without RLKitRunManager: running just one experiment at once
"""

if __name__ == '__main__':
    print("Start")

    use_wandb = True # track runs with wandb
    debug = False # short runs
    transfer = True

    #####
    # todo: Use Prediction option is not up to date
    use_prediction = False
    if use_prediction:
        with open("config/old/run_with_bgp.yml") as stream:
            config_file = yaml.safe_load(stream)
        wandb_project = 'test'
        seed = random.randint(0, 1000)
    #######

    if transfer: # single transfer run
        with open("../simglucose/config/run_transfer.yml") as stream:
            config_file = yaml.safe_load(stream)
        wandb_project = 'Big_run_2'
        seed = random.randint(2000, 3000)
    elif debug == True: # default debug run
        with open("../simglucose/config/default_run_debug.yml") as stream:
            config_file = yaml.safe_load(stream)
        wandb_project = 'test'
        seed = random.randint(1000, 2000)
    else: # one long run and loading default parameter
        with open("../simglucose/config/default_run.yml") as stream:
            config_file = yaml.safe_load(stream)
        wandb_project = 'BGC'
        seed = random.randint(0, 1000)


    ################## Argument Parser: ######################
    parser = argparse.ArgumentParser(description='Script for running one experiment at once.')

    parser.add_argument("--base_name", help="Name of the base experiment", type=str,
                        default=config_file["base_name"])
    parser.add_argument("--patient", help="Name of the patient", type=str, default=config_file["patient"])
    parser.add_argument("--seed_number", help="Seed number", type = int, default=seed)
    #
    parser.add_argument("--transfer_run", help="warm start with existing model", type=bool,
                        default=config_file['transfer_run'])
    parser.add_argument("--transfer_init", help="directory of existing model", type=str,
                        default=config_file['transfer_init'])

    # simulator related:
    parser.add_argument("--recommend_glucose", help="If/When extra recommended glucose is intaken ",
                        default=config_file["recommend_glucose"])
    parser.add_argument("--recommend_glucose_penalty", help="Penalty for recommended meals", type=int,
                        default=config_file["recommend_glucose_penalty"])
    ####
    parser.add_argument("--physical_activity", help="Whether pateints are physically active", type=str,
                        default=config_file["physical_activity"])
    parser.add_argument("--include_hr_in_obsState", help="Whether Heart Rate is part of the observation space", type=str,
                        default=config_file["include_hr_in_obsState"])

    # rl_algorithm related:
    parser.add_argument("--num_epochs", help="Number of epochs", type = int,
                        default=config_file["num_epochs"])
    parser.add_argument("--num_steps_per_epoch", help="Number of steps per epochs", type=int,
                        default=config_file["num_steps_per_epoch"])
    parser.add_argument("--num_steps_per_eval", help="Number of steps per evaluation", type=int,
                        default=config_file["num_steps_per_eval"])
    parser.add_argument("--num_eval_runs", help="Number of evaluation runs for simulation", type=int,
                        default=config_file["num_eval_runs"])
    parser.add_argument("--n_sim_days", help="Number of simulation days", type=int,
                        default=config_file["n_sim_days"])

    parser.add_argument("--reward_function", help="Name of the reward function", type = str,
                        default=config_file["reward_function"])
    parser.add_argument("--reward_bias", help="reward bias", type=int, default=0)
    parser.add_argument("--reward_function_param", help="Reward function parameter", type = int,
                        default=config_file["reward_function_parameter"])

    parser.add_argument("--use_bg_prediction", help="Specify if using blood glucose prediction model", type = bool,
                        default=config_file["use_bg_prediction"])

    args = parser.parse_args()
    num_steps_per_epoch=5760
    ## Alternatively you one can add a config file as parser arguments, but than all arguments have to be added there
    ## the parameter definifion has to be changed e.g. base_name = args.base_name to base_name = config_file["name"]
    ## Run e.g. with: --config_path = "../simglucose/default_run.yml"
    # parser.add_argument("--config_path",
    #                     help="Path to the config file with experiment settings of runs without prediction.",
    #                     default="../simglucose/config/default_run.yml")  # default=None)
    # with open(args.config_path, "r") as stream:
    #     config_file = yaml.safe_load(stream)


    # wandb
    if use_wandb:
        os.environ["WANDB_SILENT"] = "true" # silences wandb outputs to the terminal
        #wandb.login() # one-time login to wandb

    """
    The main run script. This script manages hyperparameters and experiment settings before launching the appropriate job.
    
    Many of the parameters outlines in the file are outdated or were not used for the reported experiemnts.
    The relevant parameters are included via comments. They are more-or-less grouped according to the experiment
    sets they are relevant in.
    
    Note you will need to perform a normal from-scratch run before any transfer runs can be made.
    """

    t_start = time.time()
    base_name = args.base_name
    #base_name = config_file["name"]
    save_path = './output'  # where the outputs will be saved
    full_path = '{}/{}'.format(save_path, base_name)
    source_path = './'  # the path to the location of the simglucose source code

    # General utility parameters
    # debug = False
    device_list = ['cuda:0'] #None # list of cuda device ids or None for cpu
    if torch.cuda.is_available():
            # General utility parameters
        device_list = ['cuda:0'] #None # list of cuda device ids or None for cpu
        device = 'cuda:0'  # the cuda device to default to for debug runs, can also set to 'cpu'
    elif torch.backends.mps.is_available():
        #device = torch.device('mps') 
        print("MPS is available")
        device = torch.device('cpu')     #'cpu'  # the cuda device to default to for debug runs, can also set to 'cpu'

    else:
        device = torch.device('cpu')     #'cpu'  # the cuda device to default to for debug runs, can also set to 'cpu'

            # General utility parameters
    device_list = ['cuda:0'] #None # list of cuda device ids or None for cpu
    device = 'cuda:0' #'cpu'  # the cuda device to default to for debug runs, can also set to 'cpu'


    print("Device: ", str(device))
    # Seed for the experiment 
    seed = args.seed_number
    validation_seed_offset = 1_000_000 # increment seed
    test_seed_offset = 2_000_000 # = sim_seed_mod

    # the set of virtual patients to run for, valid options are [child/adolescent/adult]#[001/.../010]
    patient=args.patient
    #person_options = (['child#0{}'.format(str(i).zfill(2)) for i in range(1, 11)] +
    # ['adolescent#0{}'.format(str(i).zfill(2)) for i in range(1, 11)] + ['adult#0{}'.format(str(i).zfill(2)) for i in range(1, 11)])

    # Transfer (warm start)
    transfer_run = args.transfer_run  # Used to differentiate RL-Scratch from RL-Trans
    # the directory where the original trained models are saved (used for warm start AND finish mod)
    transfer_init = args.transfer_init
    if transfer_run:
        use_warm_start = True
        warm_start = transfer_init
    else:
        use_warm_start = False
        warm_start = None

    use_min = 45  # used for "get_best_itr", the min BG level that is allowed to appear
    # if False, select model with the highest average score
    finish_name = 'finish_mod'   # Appendix to rollout save file for a finish=True run

    # Model Selection Strategy - Run more simulation
    finish = False # True # False  # Used to run more test seeds for (fully) trained model (run_func = finish_sac) from transfer_init-directory
    finish_mod = 'finish' # ''  # Appendix to rollout save file for a finish=True run
    finish_itr = 'bestMin{}'.format(use_min)  # Whether to use the final model or the best model according to some model selection strategy
    finish_init = None # e.g.'../data_from_runs/CompleteOutputJuli23/default_clarke_adults/default_clarke_adults;seed=121;person=adult#009;'
    if finish:
        warm_start = finish_init # this is a confusing name, use the same directory for loading


    if not os.path.exists(full_path) and not finish:
        os.makedirs(full_path)

    """
    Prediction Parameter
    """
    #if config_file["rl_algorithm"]["use_bg_prediction"] == "True":
    if args.use_bg_prediction == "True":
        # Blood Glucose prediction model parameters section, needs to be adjusted to the parameters of the trained bg prediction model
        PRED_INPUT = config_file["bg_prediction_model"]["model_parameters"]["pred_input"]  # 5*12*4
        PRED_HORIZON = config_file["bg_prediction_model"]["model_parameters"]["pred_horizon"]
        LSTM_HIDDEN_SIZE = config_file["bg_prediction_model"]["model_parameters"]["lstm_hidden_size"]
        LSTM_NUM_LAYERS = config_file["bg_prediction_model"]["model_parameters"]["lstm_num_layers"]
        LSTM_DROPOUT = config_file["bg_prediction_model"]["model_parameters"]["lstm_dropout"]
        input_dim = config_file["bg_prediction_model"]["model_parameters"]["input_dim"]  # BG & insulin
        output_dim = config_file["bg_prediction_model"]["model_parameters"]["output_dim"]  # BG

        if config_file["bg_prediction_model"]["model_type"] == "lstm":
            bg_pred_model = BiLSTMMany2Many(
                input_dim=input_dim,
                output_dim=output_dim,
                pred_window=PRED_HORIZON,
                lstm_hidden_size=LSTM_HIDDEN_SIZE,
                lstm_num_layers=LSTM_NUM_LAYERS,
                lstm_dropout=LSTM_DROPOUT,
                bidirectional=False,
                device=device)
        elif config_file["bg_prediction_model"]["model_type"] == "bilstm":
            #print(f"input_dim={input_dim}, output_dim={output_dim}")

            bg_pred_model = BiLSTMMany2Many(
                input_dim=input_dim,
                output_dim=output_dim,
                pred_window=PRED_HORIZON,
                lstm_hidden_size=LSTM_HIDDEN_SIZE,
                lstm_num_layers=LSTM_NUM_LAYERS,
                lstm_dropout=LSTM_DROPOUT,
                bidirectional=True,
                device=device)

        bg_pred_model.load_state_dict(
            torch.load(config_file["bg_prediction_model"]["model_path"], map_location=torch.device(device)))
        bg_pred_model = bg_pred_model.double()
        bg_pred_model.eval()

        bg_model_params = {"pred_model": bg_pred_model,
                           "input_dim": input_dim,
                           "output_dim": output_dim,
                           "lstm_dropout": LSTM_DROPOUT,
                           "lstm_num_layers": LSTM_NUM_LAYERS,
                           "lstm_hidden_size": LSTM_HIDDEN_SIZE,

                           "pred_input": PRED_INPUT,
                           "pred_horizon": PRED_HORIZON,
                           "model_path": config_file["bg_prediction_model"]["model_path"],
                           "pred_type": config_file["bg_prediction_model"]["pred_type"],
                           "x_scaler_path": config_file["bg_prediction_model"]["x_scaler_path"],
                           "y_scaler_path": config_file["bg_prediction_model"]["y_scaler_path"],
                           "device": device,
                           "model_type": config_file["bg_prediction_model"]["model_type"],
                           "reward_alpha": float(config_file["rl_algorithm"]["alpha_param"])}

    else:
        bg_model_params = {"pred_model": None,
                           "pred_horizon": 0,
                           "x_scaler_path": None,
                           "y_scaler_path": None
                           }

    use_model = False  # boolean. If true, an external model is used to predict the next state
    model = None # external model for predicting the next state

    """
    Model: Environment parameters
    """
    # Varying meal timing
    time_std = None  # None -> Use RandomBalancedScenario

    # lowest and highest BG values; when to start a new rollout
    reset_lim = {'lower_lim': 30, 'upper_lim': 600}

    # -------------STATE SPACE----------------
    # default state space: cgm and insulin hist

    include_time = True #in state/observation space

    # Oracle-SAC: To enable Oracle SAC (replace observed state with 13-dim ground truth state, changes network structure)
    use_ground_truth = False

    # SAC-MA:
    # add announced meal to the state space:
    include_meal=  None # "hist" # None # whether announced meal is part of state/observation space, as "hist" or as "future" values
    # add announced meal to scenario and history: necessary for include_meal
    early_announcement = 20 #None or how much before (noisy announced)meal time the meal is announced in min
    announce_amount_error = 0.17 # error in the amount of meal that is announced
    announce_time_error_std = 5 # error in the announced time
    announce_miss_prob = 0.2 # probability that an upcomming meal is not announced
    announcement_std = 0 # not used for now # error in announcement_time # announcement_time = meal_time - early_announcement +- announcement_std

    # early_announcement must be not None for this:
    residual_bolus = False  # change action according to the (completely correct) announced meal by giving bolus in env
    # carb_error_std = 0, # integer, indicating the deviation of the actual carb intake from the meal amount recorded in the meal schedule. (residual bolus case)
    # carb_miss_prob = 0, # integer, indicating the probability that the meal appeared in the meal schedule is skipped. (residual bolus case)

    # Physical Activity: only works for adult#001 and adolescent#001, and not with meal announcement together
    physical_activity = args.physical_activity # None or "sportScenario" (or "HeartRate")
    sport_intensity = 0.6
    sport_duration = 30
    sport_probability = 0.6
    sport_time = 16
    include_hr_in_obsState= args.include_hr_in_obsState

    # Universal ------------ACTION SPACE-----------------
    # "basal" or integer. If "basal",  scale the action such that the maximum amount of insulin delivered over a 5-minute interval is roughly equal to a normal meal bolus for each individual;
    # otherwise it's a scaling factor by which the action is multiplied.
    action_scale = 'basal'
    basal_scaling = 43.2  # integer, a scale parameter used when action_scale is "basal" (43.2)
    action_bias = 0  # integer, bias of the insulin dose, probably related to the noise of insulin pump

    # recommend meal if cgm level is low:
    # options should be: None/'off' or ("by_controller" (include in action space), "bg_low", "fast_decreasing", "prediction_low")
    recommend_glucose = args.recommend_glucose #'off' #"bg_low" #'bg_low' #only implemented option yet
    low_bound = 70 # only used if recommendation does not come from the agent/in action space
    recommend_glucose_penalty = args.recommend_glucose_penalty# 100  # whether correcting Hypoglycemia is done: None (no extra meal added to scenario) or int (penalty reward)
    recommend_amount = 15

    # Defining custom reward function and its potential parameters:
    if args.reward_function_param:
        reward_fun_parameter = args.reward_function_param
    else:
        reward_fun_parameter = None
    reward_fun = args.reward_function # string

    # Augmented Reward Function
    reward_bias = args.reward_bias
    termination_penalty = 1e5 # None or integer to avoid early termination (e.g. because of to high or low BG value)

    # Realistic Variation in training data
    update_seed_on_reset = True

    """
    RL-Algorithm Parameters
    """

    collection_mode = 'online' #'online' # or 'batch'

    #Training parameters
    if transfer_run:
        num_epochs = args.num_epochs
    else:
        num_epochs = args.num_epochs
    num_steps_per_epoch = args.num_steps_per_epoch #5760  # 20days
    num_steps_per_eval = args.num_steps_per_eval  # 2880 (BG Measurements) corresponds 10 Days CGM

    #Simulation
    num_eval_runs = args.num_eval_runs #100 # Varying amount of evaluation (simulations) of the best iteration
    n_sim_days = args.n_sim_days #10  # length of the simulation per episode, number of simulation days

    model_type = 'sac' # todo: implement and test sac2 AND model as arg param


    # Parameters for the Soft Actor Critic algorithm:
    snapshot_gap = 1
    batch_size = 256
    #max_path_length = num_steps_per_epoch
    discount = 0.99
    # reward_scale = 1
    # soft_target_tau = .005
    policy_lr = 3e-4  # policy learning rate
    qf_lr = 3e-4  # Q function learning rate #used twice in SAC2?
    vf_lr = 3e-4  # value function learning rate #also learning rate of the second Q Network in sac2

    #save_environment = True,
    #replay_buffer_size = int(1e6),
    #weight_decay = 0,
    #gradient_max_value = None,
    #save_replay_buffer = False,


    """
    Network structure: rnn
    """
    # todo: different network structures (maybe new run file)

    rnn_size = 128
    rnn_layers = 2
    ground_truth_network_size = 256
    loss_function = nn.SmoothL1Loss


    ########################### Running ##################################
    #random_name_addition = random.randint(100, 999)

    # Saving directory for this iteration
    #run_name = '{}'.format(base_name)
   
    #run_name += ';seed={}'.format(seed)
    run_name = 'seed={}'.format(seed)
    run_name += ';person={}'.format(patient)
    #run_name += ';{}'.format(random_name_addition)
    run_name += ';'  # allows easily splitting of .pkl
    save_name = '{}/{}/{}'.format(save_path, base_name, run_name)
    # Generate a random number for the file name
    random_number = random.randint(100, 999)

    # Create the file name
    #file_name = f"run_name_{random_number}.txt"

    # Write the run_name to the file
    #with open(file_name, "w") as file:
    #    file.write(save_name)
    # Parameters in Dictionary
    variant = dict(
        #Algorithm-Parameters later given to Soft Actor Critic (2)
        algo_params=dict(
            collection_mode=collection_mode,
            num_epochs=num_epochs,
            num_steps_per_epoch=num_steps_per_epoch,
            num_steps_per_eval=num_steps_per_eval,
            batch_size=batch_size, #Batch Size
            max_path_length=num_steps_per_epoch,
            discount=discount,
            reward_scale=1,
            soft_target_tau=.005,
            policy_lr=policy_lr,
            qf_lr=qf_lr,
            vf_lr=vf_lr, #
            save_environment=True,
            device=device,
            replay_buffer_size=int(1e6),
            weight_decay=0,
            gradient_max_value=None,
            save_replay_buffer=False,
            validation_seed_offset=validation_seed_offset,
        ),
        # Environment and network Parameters
        device=device,  # device cpu or gpu
        patient_name=patient, #person, # the patient name i.e. "adolescent#003"
        base_seed=seed, # seed value
        run_name=run_name,
        source_dir=source_path, # the path to the location of the simglucose source code
        log_dir=save_name,
        bg_model_params=bg_model_params,
        reward_fun_parameter=reward_fun_parameter, #None, only for dynamic rewards
        reward_fun=reward_fun,
        sim_seed_mod=test_seed_offset,
        n_sim_days=n_sim_days,  # length of the simulation per episode, number of simulation days
        model_type=model_type,  # type of the RL algorithm, models: sac (or sac2)
        include_time=include_time,  # include time information in the observation space
        include_meal=include_meal,  # include meal information in the observation space
        layernorm=False, # whether to use layer normalization in the ground truth RL algorithm
        reset_lim=reset_lim,
        #Network structure:
        use_ground_truth=use_ground_truth, # if true, then Oracle (FlattenMlp, fully connected)
        net_size=ground_truth_network_size,
        fancy=False,# whether to use fancy RL algorithm (FamcuCNNQ networks for V and Q networks, and FancyCNNTanhGaussianPolicy for Policy network)
        rnn=True, # use recurrent neural network in the RL algotihtm (SimpleGRUQ networks for V and Q networks, and GRUTanhGaussianPolicy for Policy network)
        rnn_size=rnn_size, # size of the rnn model
        rnn_layers=rnn_layers, # number of layers of the rnn model
        n_hours=4, # the size of the observation space # hours of cgm observation data to provide temporal context
        norm=False, # normalize the observation space
        loss_function=loss_function,
        time_std=time_std,
        snapshot_gap=snapshot_gap,
        load=False, # whether to load the environment from PKL file when reseting the environment.
        use_pid_load=False, # initialize the RL with the PID generated simulation data; state is initialized by controlling bg with pid contorller for 1 day?
        hist_init=True, #True, # whether to initialize the RL algorithm with the historical data; state is initialized by loading {patient_name}_data.pkl.
        use_old_patient_env=False, # whether to load the environment with the old patient data when reseting the environment.
        action_cap=None, # the upper limit for the action space values (insulin dosages)
        action_bias=action_bias,
        action_scale=action_scale,
        # meal_announce=meal_announce, #None or integer. If integer, future meal amount and meal time are added to the state. # whether to announce the meal in the observation space
        announce_amount_error=announce_amount_error,
        announce_time_error_std = announce_time_error_std,
        announce_miss_prob = announce_miss_prob,
        early_announcement=early_announcement,
        announcement_std=announcement_std,
        residual_basal=False, #boolean. If true, add patient_specific basal insulin rate to the action. # whether to add patient_specific basal insulin rate to the action. Its calculated from the formula: body_weight * u2ss / 6000
        residual_bolus=residual_bolus, #boolean. If true, add meal bolus to the action when there is an upcoming meal. # whether to add meal bolus to the action, based on the annouced meal carbs.
        residual_PID=False, #boolean. If true, add insulin rate determined by the PID controller to the action. # whether to add PID generated insulin dosages to the action.
        fake_gt=False, #boolean. If true, state = [cgm, iob]; otherwise  state is the ground truth 13D patient state vector. # wheter to extend observation space with the state = [cgm, iob]; otherwise  state is the ground truth 13D patient state vector.
        fake_real=False, #boolean. If true, state is an unrolled vector of repeated ground truth states # whether to use unrolled vector of repeated ground truth states as the observation space.
        suppress_carbs=False,  # whether to suppress the meal carbs from the observation space (setting 3 ground truth values x0, x1, and x2 to 0, namely stomach solid, stomach liquid, and gut = empty glucose in stomach and intestine)
        limited_gt=False,  # whether to add information about plasma glucose and insulin on board to the observation (iob) space.
        termination_penalty=termination_penalty,
        dilation=False, # whether to use dilation in the RNN networks of RL algorithm

        warm_start=warm_start,

        weekly=False, # boolean. If true, create weekend scenario for weekends and include binary weekend flag in the observation space.
        use_model=use_model, # whether to use an external model is used to predict the next state given the current ground truth 13D patient state vector, CHO and insulin. (basicaly not using Uva/Padova model but something else)
        model=model, #external model for predicting the next state
        model_device='cpu', # cpu or gpu if available # device for withch the model is loaded to
        start_date=None, #simulation start date. default Simulation starts at 2022/01/01 0:00 (if start_date is None) is set in (simglucose.envs.simglucose_gym_env) DeepSACT1DEnv
        update_seed_on_reset=update_seed_on_reset,
        num_eval_runs=num_eval_runs,
        deterministic_meal_time=False, # whether to use deterministic meal time in the meal scenario generator. (deterministic in the normal scenario defined in RandomBalancedScenario.)
        deterministic_meal_size=False, # whether to use deterministic meal size in the meal scenario generator. (deterministic in the normal scenario defined in RandomBalancedScenario.)
        deterministic_meal_occurrence=False, # whether to use deterministic meal occurrence in the meal scenario generator. (in the normal scenario defined in RandomBalancedScenario.)
        basal_scaling=basal_scaling, # Scaling factor for the basal insulin dosages.
        deterministic_init=False,
        harrison_benedict_sched=True,  # whether to use the harrison_benedict meal schedule algorithm.
        restricted_sched=False,
        meal_duration=5,  # duration of the meal in minutes, specifying the meal duration in RandomBalancedScenario and SemiRandomBalancedScenario.
        # question: is 5 min a good meal duration?
        use_custom_meal=False, # whether to use custom meal scenario generator.(custom balanced scenario is generated.)
        custom_meal_num=3, # specifying the number of custom meals when use_custom_meal is True.
        custom_meal_size=1, #specifying the size of custom meals when use_custom_meal is True.
        independent_init=None, # the seed for the random initialization for pytorch. If None, then it will be set to the same value as the base_seed.
        rolling_insulin_lim=None, # If integer, it defines the maximum sum of insulin dose accumulated from previous 12 steps till the current step.
        unrealistic=False, # generating unrealistinc meal scenario, where meal times and sizes are constant. (create unrealistic scenario defined in RandomBalancedScenario.)
        reward_bias=reward_bias,  # integer, contributing to the actual reward.

        # finish_mod=finish_mod,
        # finish_itr=finish_itr, #string # Whether to use the final model or the best model according to some model selection strategy
        use_min=use_min,

        # carb_error_std=0, # indicating the probability that the meal appeared in the meal schedule is skipped.(in residual bolus)
        # carb_miss_prob=0, # indicating the deviation of the actual carb intake from the meal amount recorded in the meal schedule.(in residual bolus)
        recommend_glucose=recommend_glucose,
        low_bound=low_bound,
        recommend_glucose_penalty=recommend_glucose_penalty,
        recommend_amount=recommend_amount,
        physical_activity=physical_activity,
        sport_intensity = sport_intensity,
        sport_duration = sport_duration,
        sport_time= sport_time,
        sport_probability = sport_probability,
        include_hr_in_obsState=include_hr_in_obsState,
        use_wandb = use_wandb
    )

    #print("First" + str(variant))

    print('1 Jobs Launched')

    if variant["use_wandb"]:
        # add configs for the wandb logging::
        # config_file['meal_rec'] = [variant['recommend_glucose'], variant['low_bound'], variant['recommend_glucose_penalty'], variant['recommend_amount']]
        
        #initialisation of wandb logging for run using a project name
        wandb.init(
             project=wandb_project,
             entity="inda_bgc",
             name=f"{base_name}+{random_number}",
             config=config_file,
             reinit=True,
             )

    if finish:
        print(variant['log_dir'])

        rlfs.run_final_simulation(variant=variant, # variant
                   sim_init=finish_init, #directory of model
                   finish_itr=finish_itr, # selection strategey of iteration: int, 'final', 'best' (default, used in all other cases); and infix of output file
                   finish_name=finish_name, # name appendix/suffix
                   )

    else:
        print("Start SAC")
        run_em_sac(variant=variant) # Soft actor Critic

    print('Finished {}'.format(base_name))
    print('Total Time:', timedelta(seconds=time.time()-t_start))
    wandb.finish()