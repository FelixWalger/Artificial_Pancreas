import os
import joblib
import numpy as np
from datetime import datetime
import torch.nn as nn
import torch
from torch.utils.data import DataLoader
from utils.pytorchtools import EarlyStopping
from preprocessing import split_scale_data, split_scale_ohio_data
from datasets import WindowDatasetMany2Many
from models import LSTMMany2Many, CnnLstmMany2ManyBig, BiLSTMMany2Many
from lstm_encoder_decoder import lstm_seq2seq
from tqdm import tqdm
from sklearn.metrics import mean_squared_error, mean_absolute_error
import plotly.graph_objects as go
from clark_error_grid.ClarkeErrorGridPlotly import clarke_error_grid
import wandb
import pandas as pd
from icecream import ic

 
time_now = datetime.now().strftime('%Y%m%d_%H%M%S')

NUM_EPOCHS = 300
PRED_INPUT = 48 # 5*12*4
PRED_HORIZON = 6
BATCH_SIZE = 128
LSTM_HIDDEN_SIZE = 96
LSTM_NUM_LAYERS = 1
LSTM_DROPOUT = 0.3
LEARNING_RATE = 0.0001
OPTIMIZER = "adam"
DATASET_TYPE = "simulator" #"ohio" / "simulator"
OHIO_DATASETS = ['2018', '2020']
SCALE_DATA = False
MODEL_TYPE = "bilstm" # "cnn-lstm"/"bilstm"/"lstm"/"lstm_seq2seq"
INPUTS = 'bg_ins' # 'bg_ins_carbs'/'bg_ins'
LOSS_FUNCTION = "RMSE" # 'RMSE'/'MSE'/'MAE'
TRAINING_TYPE = "recursive" # parameter for lstm_seq2seq: 'mixed_teacher_forcing'/'teacher_forcing'/'recursive'

#ENCODER_INPUT_SIZE = 2

patient_name = "adolescent#007"
controller_type = 'sac'

debugging = False
sweep_run = True
transfer = False
transfer_model_path = "saved_models/checkpoint_fallen-sweep-1_20221102_172005.pt"

if debugging:
    os.environ["WANDB_SILENT"] = "true"

wandb_project_name = "all_models_test_new"

if sweep_run:
    wandb.init(project=wandb_project_name, entity="maciejcn")
    config = wandb.config
else:
    wandb.init(project=wandb_project_name, entity="maciejcn", config={"num_epochs": NUM_EPOCHS,
                                                                   "pred_input_size": PRED_INPUT,
                                                                   "pred_horizon": PRED_HORIZON,
                                                                   "optimizer": OPTIMIZER,
                                                                   "dataset_type": DATASET_TYPE,
                                                                   })
    wandb.config.update({
        "num_epochs": NUM_EPOCHS,
        "pred_input_size": PRED_INPUT,
        "pred_horizon": PRED_HORIZON,
        "batch_size": BATCH_SIZE,
        "lstm_hidden_size": LSTM_HIDDEN_SIZE,
        "lstm_num_layers": LSTM_NUM_LAYERS,
        "lstm_dropout": LSTM_DROPOUT,
        "learning_rate": LEARNING_RATE,
        "optimizer": OPTIMIZER,
        "dataset_type": DATASET_TYPE,
        "scale_data": SCALE_DATA,
        "model_type": MODEL_TYPE,
        "inputs": INPUTS,
        #"encoder_input_size": ENCODER_INPUT_SIZE,
        "loss_function": LOSS_FUNCTION,
        "training_type": TRAINING_TYPE,
        "sim_data_ctrl": controller_type
    })
    config = wandb.config

print('config val: ', config.lstm_hidden_size)

wandb_run_name = wandb.run.name

if config.inputs == "bg_ins_carbs":
    input_features_ohio = ['glucose_level.value', 'bolus.dose', 'meal.carbs']
elif config.inputs == "bg_ins":
    input_features_ohio = ['glucose_level.value', 'bolus.dose']
output_features_ohio = ['glucose_level.value']

input_features_simulator = ['CGM', 'insulin']
#input_features_simulator = ['val']
output_features_simulator = ['CGM']
#output_features_simulator = ['val']

# choosing different data sources, depending on the dataset type (Ohio/Simulated data)
if DATASET_TYPE == "simulator":

    input_cols = input_features_simulator
    output_cols = output_features_simulator

    X = []
    Y = []
    file_paths = []
    file_names = []
    data_path = f'../maciej_notebooks/sim_results/{controller_type}/{patient_name}/'
    #data_path = "data/synthetic_data/"

    print(os.listdir(data_path))



    for sim in os.listdir(data_path):

        if ".csv" in sim:
            file_df = pd.read_csv(data_path+sim)
        else:
            with open(data_path + sim, 'rb') as f:
                file_df = joblib.load(f)

            file_df = file_df[289:]

        X.append(file_df[input_cols])
        Y.append(file_df[output_cols])
        file_paths.append(data_path + sim)
        file_names.append(sim)

    X_train, Y_train, X_test, Y_test, X_val, Y_val, x_scaler, y_scaler = split_scale_data(X, Y, scale_data=config.scale_data)
    
elif DATASET_TYPE == "ohio":

    input_cols = input_features_ohio
    output_cols = output_features_ohio

    data_path = '../../OhioData/OhioT1DMcsv'

    X_train, Y_train, X_test, Y_test, X_val, Y_val, x_scaler, y_scaler = split_scale_ohio_data(data_path, input_cols, output_cols, OHIO_DATASETS, scale_data=config.scale_data)

wandb.log({
    'data_path': data_path,
    'input_features': input_cols,
    'output_features': output_cols,
    'ohio_datasets': OHIO_DATASETS
           })

if config.scale_data:
    joblib.dump(x_scaler, f'saved_models/{wandb_project_name}_{wandb_run_name}_{time_now}_std_scaler_x.bin', compress=True)
    joblib.dump(y_scaler, f'saved_models/{wandb_project_name}_{wandb_run_name}_{time_now}_std_scaler_y.bin', compress=True)

# Creating Pytorch datasets and data loaders.
train_dataset = WindowDatasetMany2Many(X_train, Y_train, config.pred_input_size, config.pred_horizon, shuffle=False)
print(f'train_dataset len: {train_dataset.length}')
train_dataloader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)

test_dataset = WindowDatasetMany2Many(X_test, Y_test, config.pred_input_size, config.pred_horizon, shuffle=False)
print(f'test_dataset len: {test_dataset.length}')
test_dataloader = DataLoader(test_dataset, batch_size=config.batch_size)

val_dataset = WindowDatasetMany2Many(X_val, Y_val, config.pred_input_size, config.pred_horizon, shuffle=False)
print(f'val_dataset len: {val_dataset.length}')
val_dataloader = DataLoader(val_dataset, batch_size=config.batch_size)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

input_dim = len(input_cols)
output_dim = len(output_cols)

if transfer:
    #Loading pretrained model
    model = LSTMMany2Many(
        input_dim,
        output_dim,
        pred_window=config.pred_horizon,
        lstm_hidden_size=config.lstm_hidden_size,
        lstm_num_layers=config.lstm_num_layers,
        lstm_dropout=config.lstm_dropout).to(device)

    model.load_state_dict(torch.load(transfer_model_path, map_location=torch.device(device)))
    
    # reseting wieghts of the last two fully connected layers
    for name, layer in model.named_children():
        if name == "fc5" or name == "fc8":
            print(f"{name} ---> {layer}")
            for n, l in layer.named_modules():
                if hasattr(l, 'reset_parameters'):
                    print(f'Reset trainable parameters of layer = {l}')
                    l.reset_parameters()
    
else:
    if config.model_type == "cnn-lstm":
        model = CnnLstmMany2ManyBig(
            input_dim,
            output_dim,
            pred_window=config.pred_horizon,
            lstm_hidden_size=config.lstm_hidden_size,
            lstm_num_layers=config.lstm_num_layers,
            lstm_dropout=config.lstm_dropout).to(device)
    elif config.model_type == "lstm":
        model = LSTMMany2Many(
            input_dim,
            output_dim,
            pred_window=config.pred_horizon,
            lstm_hidden_size=config.lstm_hidden_size,
            lstm_num_layers=config.lstm_num_layers,
            lstm_dropout=config.lstm_dropout).to(device)
    elif config.model_type == "bilstm":
        model = BiLSTMMany2Many(
            input_dim,
            output_dim,
            pred_window=config.pred_horizon,
            lstm_hidden_size=config.lstm_hidden_size,
            lstm_num_layers=config.lstm_num_layers,
            lstm_dropout=config.lstm_dropout,
            bidirectional=True).to(device)
    elif config.model_type == "lstm_seq2seq":
        model = lstm_seq2seq(
            encoder_input_size=input_dim,
            encoder_hidden_size=config.lstm_hidden_size,
            encoder_num_layers=config.lstm_num_layers,
            decoder_input_size=output_dim,
            decoder_hidden_size=config.lstm_hidden_size,
            decoder_num_layers=config.lstm_num_layers,
            output_size = output_dim,
            pred_horizon=config.pred_horizon,
            batch_size=config.batch_size,
            training_prediction=config.training_type).to(device)

wandb.log({"model_architecture":model})

model = model.double()

if config.loss_function=="MSE" or config.loss_function=="RMSE":
    loss_fn = nn.MSELoss()
elif config.loss_function=="MAE":
    loss_fn = nn.L1Loss()
else:
    "loss function provided is not correct"
    
print(model)

optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
checkpoint_path = f'saved_models/{wandb_project_name}_checkpoint_{wandb_run_name}_{time_now}.pt'
early_stopping = EarlyStopping(patience=10, verbose=True, path=checkpoint_path)


def train_one_epoch(epoch_index, wandb_writer):
    running_loss = 0.
    last_loss = 0.

    for i, data in tqdm(enumerate(train_dataloader), total=int(train_dataset.length/config.batch_size)+1):
        # Every data instance is an input + label pair
        inputs, labels = data
        inputs = inputs.double()
        labels = labels.double()
        # Zero your gradients for every batch!
        optimizer.zero_grad()

        # Make predictions for this batch
        if config.model_type == "lstm_seq2seq":
            outputs, hidden = model(inputs, labels)
            outputs = outputs.reshape(labels.shape[0], -1, 1)
        else:
            outputs = model(inputs).reshape(labels.shape[0], -1, 1)

        # Compute the loss and its gradients
        if config.loss_function == "RMSE":
            loss = torch.sqrt(loss_fn(outputs, labels)) # RMSE
        else:
            loss = loss_fn(outputs, labels) # MSE or MAE
        
        loss.backward()

        # Adjust learning weights
        optimizer.step()

        # Gather data and report

    train_loss = running_loss/i
    
    return train_loss


timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
epoch_number = 0
best_val_loss = 1000

wandb.watch(model)

for epoch in range(config.num_epochs):
    print(f'EPOCH {epoch_number + 1}:')

    # Make sure gradient tracking is on, and do a pass over the data
    model.train(True)
    if epoch==10:
        print("initialization complete")
    train_avg_loss = train_one_epoch(epoch_number, wandb)

    # We don't need gradients on to do reporting
    model.train(False)
    print(model)

    running_val_loss = 0.0

    with torch.no_grad():
        for i, val_data in enumerate(val_dataloader):
            val_inputs, val_labels = val_data
            val_inputs = val_inputs.double()
            val_labels = val_labels.double()

            if config.model_type == "lstm_seq2seq":
                val_outputs, val_hidden = model(val_inputs, val_labels)
                val_outputs = val_outputs.reshape(val_labels.shape[0], -1, 1)
            else:
                val_outputs = model(val_inputs).reshape(val_labels.shape[0], -1, 1)
            if config.loss_function == "RMSE":
                val_loss = torch.sqrt(loss_fn(val_outputs, val_labels)).detach().item()
            else:
                val_loss = loss_fn(val_outputs, val_labels).detach().item()
                
            running_val_loss += val_loss
            
        val_avg_loss = running_val_loss/i
        

    print(f'LOSS train {train_avg_loss} valid {val_avg_loss}')

    # Log the running loss averaged per batch
    # for both training and validation
    wandb.log({'training_avg_loss': train_avg_loss, 'validation_avg_loss': val_avg_loss, "epoch": epoch_number + 1})

    early_stopping(val_avg_loss, model)

    if early_stopping.early_stop:
        print("Early stopping")
        break
    
    epoch_number += 1

# Evaluate model

model.load_state_dict(torch.load(checkpoint_path))
model.eval()


def get_predictions(test_dl, model):
    predictions, actuals = list(), list()
    for i, (inputs, targets) in enumerate(test_dl):
        # evaluate the model on the test set
        inputs = inputs.double()
        targets = targets.double()
        if config.model_type == "lstm_seq2seq":
            yhat = model.predict(inputs).reshape(targets.shape[0], -1, 1)
        else:
            yhat = model(inputs).reshape(targets.shape[0], -1, 1)
        # retrieve numpy array
        yhat = yhat.detach().cpu().numpy()
        actual = targets.cpu().numpy()

        # store
        predictions.append(yhat)
        actuals.append(actual)
    predictions, actuals = np.vstack(predictions), np.vstack(actuals)

    return predictions, actuals


predictions, targets = get_predictions(test_dataloader, model)

predictions = predictions[::config.pred_horizon].reshape(-1)
targets = targets[::config.pred_horizon].reshape(-1)

if config.scale_data:
    predictions_non_scaled = y_scaler.inverse_transform(predictions.reshape(-1, 1)).reshape(-1)
    targets_non_scaled = y_scaler.inverse_transform(targets.reshape(-1, 1)).reshape(-1)
else:
    predictions_non_scaled = predictions.reshape(-1, 1).reshape(-1)
    targets_non_scaled = targets.reshape(-1, 1).reshape(-1)

MSE = mean_squared_error(targets_non_scaled, predictions_non_scaled)
RMSE = mean_squared_error(targets_non_scaled, predictions_non_scaled, squared=False)
MAE = mean_absolute_error(targets_non_scaled, predictions_non_scaled)

wandb.log({"MSE_test": MSE,
           "RMSE_test": RMSE,
           "MAE_test": MAE})

len_so_far = 0

for i in range(len(X_test)):

    current_file_len = X_test[i].shape[0]-config.pred_horizon-config.pred_input_size+1

    predictions_subset = predictions_non_scaled[len_so_far:len_so_far+current_file_len]
    targets_subset = targets_non_scaled[len_so_far:len_so_far+current_file_len]

    MSE_subset = mean_squared_error(targets_subset, predictions_subset)
    RMSE_subset = mean_squared_error(targets_subset, predictions_subset, squared=False)
    MAE_subset = mean_absolute_error(targets_subset, predictions_subset)   

    len_so_far += current_file_len

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(len(predictions_subset)), y=predictions_subset, name="predictions"))
    fig.add_trace(go.Scatter(x=np.arange(len(targets_subset)), y=targets_subset, name="target"))
    fig.update_layout({"title": f"Blood Glucose Prediction on {i}th test dataset, MSE={MSE_subset}, RMSE={RMSE_subset}, MAE={MAE_subset}", 
                       "xaxis_title":"Data point", 
                       "yaxis_title":"Blood glucose level (mg/dL)"})
    wandb.log({f"chart": fig})

# Calculating Clark Error Grid

clark_plot, zones = clarke_error_grid(targets_non_scaled, predictions_non_scaled)

wandb.log({"clark_grid_error_chart": clark_plot})

wandb.log({
    "CEG_A": zones[0],
    "CEG_B": zones[1],
    "CEG_C": zones[2],
    "CEG_D": zones[3],
    "CEG_E": zones[4]})
