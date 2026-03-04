import torch
from torch import Tensor
from sklearn.preprocessing import StandardScaler
import numpy as np
import os
import pandas as pd
import random
from icecream import ic


def split_scale_data(X_data, Y_data, train_split_ratio=0.7, test_split_ratio=0.2, scale_data=True, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):

    n_train_files = int(np.ceil(len(X_data)*train_split_ratio))
    n_test_files = int(np.floor(len(X_data)*test_split_ratio))

    print(f'n_train_files: {n_train_files}')
    print(f'n_test_files: {n_test_files}')
    
    # adding randomization into file selection
    files_indexes = list(np.arange(len(X_data)))
    X_train_indexes = random.sample(files_indexes, n_train_files)
    
    X_train = [X_data[i] for i in X_train_indexes]
    Y_train = [Y_data[i] for i in X_train_indexes]

    files_indexes = [i for i in files_indexes if i not in X_train_indexes]
    X_test_indexes = random.sample(files_indexes, n_test_files)
    
    X_test = [X_data[i] for i in X_test_indexes]
    Y_test = [Y_data[i] for i in X_test_indexes]
    
    files_indexes = [i for i in files_indexes if i not in X_test_indexes]
    
    X_val = [X_data[i] for i in files_indexes]
    Y_val = [Y_data[i] for i in files_indexes]
    
    #X_train = X_data[:n_train_files]
    #Y_train = Y_data[:n_train_files]

    #X_test = X_data[n_train_files:n_train_files+n_test_files]
    #Y_test = Y_data[n_train_files:n_train_files+n_test_files]

    #X_val = X_data[n_train_files+n_test_files:]
    #Y_val = Y_data[n_train_files+n_test_files:]

    X_std_scaler = StandardScaler()
    Y_std_scaler = StandardScaler()

    for dataset in X_train:
        X_std_scaler.partial_fit(dataset)

    for dataset in Y_train:
        Y_std_scaler.partial_fit(dataset)

    X_train_scaled = []
    X_test_scaled = []
    X_val_scaled = []
    Y_train_scaled = []
    Y_test_scaled = []
    Y_val_scaled = []

    if scale_data:
        for i in ['train', 'test', 'val']:
            eval(f'X_{i}_scaled').append([Tensor(X_std_scaler.transform(data)).to(device) for data in eval(f'X_{i}')])
            eval(f'Y_{i}_scaled').append([Tensor(Y_std_scaler.transform(data)).to(device) for data in eval(f'Y_{i}')])
    else:
        for i in ['train', 'test', 'val']:
            eval(f'X_{i}_scaled').append([Tensor(data.values).to(device) for data in eval(f'X_{i}')])
            eval(f'Y_{i}_scaled').append([Tensor(data.values,).to(device) for data in eval(f'Y_{i}')])

    return X_train_scaled[0], Y_train_scaled[0], X_test_scaled[0], Y_test_scaled[0], X_val_scaled[0], Y_val_scaled[0], X_std_scaler, Y_std_scaler


def split_scale_ohio_data(data_path, input_columns, output_columns, datasets=['2018', '2020'], scale_data=True, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):

    path = '../../OhioData/OhioT1DMcsv'

    X_train = []
    Y_train = []

    X_test = []
    Y_test = []

    X_val = []
    Y_val = []

    for year in datasets:
        train_path = f'{data_path}/{year}/train'
        for file in os.listdir(train_path):
            df = pd.read_csv(f'{train_path}/{file}')
            X_train.append(df[input_columns])
            Y_train.append(df[output_columns])

        test_path = f'{data_path}/{year}/test'
        for i, file in enumerate(os.listdir(test_path)):
            df = pd.read_csv(f'{test_path}/{file}')
            if i < 2:
                X_test.append(df[input_columns])
                Y_test.append(df[output_columns])
            else:
                X_val.append(df[input_columns])
                Y_val.append(df[output_columns])

    X_std_scaler = StandardScaler()
    Y_std_scaler = StandardScaler()

    for dataset in X_train:
        X_std_scaler.partial_fit(dataset)

    for dataset in Y_train:
        Y_std_scaler.partial_fit(dataset)

    X_train_scaled = []
    X_test_scaled = []
    X_val_scaled = []
    Y_train_scaled = []
    Y_test_scaled = []
    Y_val_scaled = []

    if scale_data:
        for i in ['train', 'test', 'val']:
            eval(f'X_{i}_scaled').append([Tensor(X_std_scaler.transform(data)).to(device) for data in eval(f'X_{i}')])
            eval(f'Y_{i}_scaled').append([Tensor(Y_std_scaler.transform(data)).to(device) for data in eval(f'Y_{i}')])
    else:
        for i in ['train', 'test', 'val']:
            eval(f'X_{i}_scaled').append([Tensor(data.values).to(device) for data in eval(f'X_{i}')])
            eval(f'Y_{i}_scaled').append([Tensor(data.values).to(device) for data in eval(f'Y_{i}')])

    return X_train_scaled[0], Y_train_scaled[0], X_test_scaled[0], Y_test_scaled[0], X_val_scaled[0], Y_val_scaled[0], X_std_scaler, Y_std_scaler