


###############
## Collection of all Functions that are used for Simulation Evaluation
# Last Updated November 2023, Miriam
###############



import os
import random
import pandas as pd
import pickle

import numpy as np
import os
import joblib
import plotly.graph_objects as go

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statistics
import glob
from tabulate import tabulate

import csv

from datetime import datetime

###################################################################################################################
##### Handle Date Frame Tables: ######################################################################################

def concatenate_tables(*tables, axis=0):
    """
    Concatenate an arbitrary number of tables along the specified axis.

    Args:
        *tables: Variable-length argument list of DataFrames to concatenate.
        axis (int, default=0): The axis along which to concatenate (0 for rows, 1 for columns).

    Returns:
        DataFrame: The concatenated DataFrame.
    """
    if len(tables) == 0:
        raise ValueError("At least one table must be provided for concatenation.")

    # Use pd.concat to concatenate the tables along the specified axis
    concatenated_table = pd.concat(tables, axis=axis, ignore_index=False)

    return concatenated_table


# In[3]:


def describe(table):
    return table.describe()


def mean_std(table, table_name=False):
    # Calculate the mean for each column
    mean_values = table.mean()

    # Calculate the standard deviation for each column
    std_values = table.std()

    # Create a summary DataFrame with columns as rows and 'Mean +- Std' as the only column
    summary_df = pd.DataFrame({'Mean TIR (± Std)': [f"{mean:.2f} (± {std:.1f})"
                                                    for mean, std in zip(mean_values, std_values)]})

    # Transpose the summary DataFrame to switch rows and columns
    summary_df = summary_df.T

    # Set the original column headers from the input table as the index
    summary_df.columns = table.columns
    if table_name:
        summary_df.index = [table_name]

    return summary_df

def sort_table(table, row, ascending=True):
    return table.sort_values(by=row, ascending=ascending)


# In[4]:


# Define the filter_row function
def filter_column(table, row):
    return table[row]

# Define a function to filter several rows
def filter_columns(table, headers):
    filtered_columns = [filter_column(table, header) for header in headers]
    return pd.concat(filtered_columns, axis=1)


# In[5]:


# Define a function to filter rows by column names and column entries
def filter_rows(table, header, values):
    # Check if the header is valid (exists in the DataFrame)
    if header not in table.columns:
        raise ValueError(f"Header '{header}' does not exist in the DataFrame.")

    # Filter the DataFrame based on the condition
    filtered_df = table[table[header].isin(values)]

    return filtered_df

def filter_seed(table, seed):
    return filter_rows(table, 'Seed', [seed])


###################################################################################################################
#### Save and Load data ###########################################################################

# In[6]:


def save_df(df, base_name, simulation_name='simulate_best'):
    df.to_csv('{}/{}_{}.csv'.format('../data_from_runs/tables',base_name,simulation_name)) # save csv table also in data_from_runs


# In[8]:

def load_sim_data(log_dir, filename):
    """

    :param log_dir: e.g. "../simglucose/output/default_clarke_allAdults/default_clarke_allAdults;seed=141;person=adult#001;"
    :type log_dir: string
    :param filename: e.g. "simulate_best_10.pkl"
    :type filename: string
    :return:
    :rtype:
    """
    sim_data=joblib.load('{}/{}'.format(log_dir,filename))
    sim_data.index = pd.to_datetime(sim_data.index)
    sim_data = sim_data.loc[sim_data.index.year == 2022]  ###### Impotant: not including the values from 2018!!!!
    return sim_data

def load_sim_data_termination (log_dir, filename):
    """

    :param log_dir: e.g. "../simglucose/output/default_clarke_allAdults/default_clarke_allAdults;seed=141;person=adult#001;"
    :type log_dir: string
    :param filename: e.g. "simulate_best_10.pkl"
    :type filename: string
    :return:
    :rtype:
    """
    sim_data = load_sim_data(log_dir, filename)

     # Find the index of the first data point where sim_data['BG'] < 5
    first_index = (sim_data['BG'] < 5).idxmax() if (sim_data['BG'] < 5).any() else None

    # Check if there is an index with sim_data['BG'] < 5
    if first_index is None:
        failure = False
    else:
        failure=True

        # Create a copy of sim_data with only data up to the failure point
        sim_data_terminated = sim_data.loc[:first_index].copy()
        sim_data=sim_data_terminated


    return sim_data, failure


def load_one_day(log_dir, simulation_file, day='2022-01-02'):
    """

    """

    # Convert the date string to a datetime.date object
    date = datetime.strptime(day, '%Y-%m-%d').date()

    # Load simulation data and access the group for the specified date
    sim_data=load_sim_data(log_dir, simulation_file)
    sim_data_by_day = sim_data.groupby(sim_data.index.date)
    single_day_data = sim_data_by_day.get_group(date) # KeyError: '2022-01-02'

    df = pd.DataFrame(single_day_data)
    df = df.round(4)

    return df

# def load_sim_data_one_run (log_dir, simulation_name= 'simulate_best', termination=True):
#     sim_data=pd.DataFrame()
#     for filename in os.listdir(log_dir):
#         # for all simulations: load simulation data und evaluate the one simulation
#         if filename.startswith(simulation_name) and filename.endswith('.pkl'):
#                 if termination:
#                     temp = load_sim_data_termination (log_dir, filename)[0]
#                 else:
#                     temp = load_sim_data(log_dir, filename)
#                 sim_data=pd.concat([sim_data, temp])
#     return sim_data


# In[9]:

###################################################################################################
##################### Evaluate Data #############################################################

def evaluate_sim_data(sim_data, blood_value='BG'):
    """

    :param sim_data: simulation data (BG, CGM, CHO, insulin, LBGI, HBGI, Risk, Magni Risk)
    :type sim_data: data frame
    :param blood_value: which value to evaluate for the time in ranges
    :type blood_value: "BG" or "CGM"
    :return:
    :rtype:
    """
    try:
        magni_mean=[sim_data["Magni_Risk"].mean()]
    except:
        magni_mean=-1

    # Create a DataFrame with the results
    result_df = pd.DataFrame({
        'Risk': [sim_data["Risk"].mean()],
        'Magni Risk': magni_mean,
        'Severe Hypo': [(sim_data[blood_value] < 50).mean() * 100],
        'Hypo': [((sim_data[blood_value] < 70) & (sim_data[blood_value] > 50)).mean() * 100],
        'TIR': [((sim_data[blood_value] >= 70) & (sim_data[blood_value] <= 180)).mean() * 100],
        'Hyper': [((sim_data[blood_value] > 180) & (sim_data[blood_value] < 300)).mean() * 100],
        'Severe Hyper': [(sim_data[blood_value] > 300).mean() * 100],
        'avgBG': [sim_data[blood_value].mean()],
        '1(0)Day insulin': [sim_data["insulin"].sum()],
        'Fail<30': [1 if sim_data[blood_value].min() < 30 else 0]
    })

    # TODO the blood_value could be included in the headers

    return result_df


# In[10]:

def evaluate_daily(sim_data, blood_value='BG'):
    """
    split sim data by days and evaluate the sim data from the single days
    """
    sim_data_by_day = sim_data.groupby(sim_data.index.date)

    eval_df=pd.DataFrame()
    for day, day_data in sim_data_by_day:
        if len(day_data[blood_value])>1:    # TODO: Fix this cutting of one data point per simulation!
            day_eval= evaluate_sim_data(day_data, blood_value=blood_value)
            eval_df=pd.concat([eval_df,day_eval])

    return eval_df


# In[11]:

def evaluate_simulations_one_run(log_dir, simulation_name= 'simulate_best', blood_value='BG', daily=True, termination=True):
    """
    ONE kind of SIMULATIONS of ONE RUN
    Calculate average risk and TiR over all simulations (with same simulation_name) of ONE LOG DIRECTORY
    return: date frame with the average risk and TiR values of log_dir's simulations

    :param log_dir: e.g. "../simglucose/output/default_clarke_allAdults/default_clarke_allAdults;seed=141;person=adult#001;"
    :type log_dir:
    :param simulation_name:
    :type simulation_name:
    :param blood_value:
    :type blood_value: 'BG' or 'CGM'
    :param daily:
    :type daily: bool
    :return:
    :rtype:
    """

    # filter base_name, seed and person from log_dir
    base_name = log_dir.split("/")[-2]

    person_start = log_dir.find("person=") + len("person=")
    person_end = log_dir.find(";", person_start)
    person = log_dir[person_start:person_end]    # TODO: könnte eine andere person in simulation sein?

    seed_start = log_dir.find("seed=") + len("seed=")
    seed_end = log_dir.find(";", seed_start)
    seed = log_dir[seed_start:seed_end]

    try:
        all_data = pd.DataFrame()

        failure_count=0

        for filename in os.listdir(log_dir):
            # for all simulations: load simulation data und evaluate the one simulation
            if filename.startswith(simulation_name) and filename.endswith('.pkl'):
                # load data from one simulation
                if termination:
                    sim_data, failure = load_sim_data_termination(log_dir, filename)
                    if failure:
                        failure_count+=1
                else:
                    sim_data = load_sim_data(log_dir, filename)
                # add sim data (daily or not) to the all_data data frame
                if daily:                                                               # does this make sense here?
                    eval=evaluate_daily(sim_data, blood_value=blood_value)
                    all_data = pd.concat([all_data,eval])
                else:
                    eval=evaluate_sim_data(sim_data, blood_value)
                    all_data = pd.concat([all_data,eval])

        if all_data.empty:
            raise ValueError("No simulation data available.")

        mean_data = all_data.mean()
        df = pd.DataFrame([mean_data], columns=all_data.columns)

        # recommendations
        try:
            rec_file = '{}/recommendations_in_{}.pkl'.format(log_dir, simulation_name)
            recommendations = joblib.load(rec_file)
            average_recommendations = statistics.mean(recommendations)
        except:
            average_recommendations = -1
            pass


        df.insert(0, "Sim stopped", failure_count)
        df.insert(0, "Rec", average_recommendations)


        # other run information
        df.insert(0, "Sim", simulation_name)
        df.insert(0, "Seed", seed)
        df.insert(0, "Person", person)
        df.insert(0, "Base", base_name)

    except:
        print(' in {} is no simulation {}'.format(log_dir, simulation_name))

        # Create a dictionary with default values of -1 for all keys
        default_values = {
            'Base': base_name,
            'Person':person,
            'Seed': seed,
            'sim_name': simulation_name,
            'Rec': -1,
            'Risk': -1,
            'Magni Risk': -1,
            'Severe Hypo': -1,
            'Hypo': -1,
            'TIR': -1,
            'Hyper': -1,
            'Severe Hyper': -1,
            'avgBG': -1,
            '10Day insulin': -1,
            'Fails': -1
        }
        # Create a list of dictionaries with default values
        data = [default_values]
        # Create a DataFrame from the list of dictionaries
        df = pd.DataFrame(data)


    #TODO: or don't call it '10Day insulin'

    # if daily:
    #     df['10Day insulin']=df['10Day insulin']*10
    #     df['risk_std_daily_intra_patient'] = [stds[0]]
    #     df['TIR_std_daily_intra_patient'] = [stds[1]]
    # else:
    #     df['risk_std_sim_intra_patient'] = [stds[0]]
    #     df['TIR_std_sim_intra_patient'] = [stds[1]]

    return df


# In[12]:

def evaluate_base_by_sim_name(base_name, output_folder = '../simglucose/output',  simulation_name='simulate_best',
                              blood_value='BG', save=False, daily=True):

    '''
    evaluate all runs with same base name
    so several patients

    base_name: folder name in output_folder directory e.g. "default_clarke_allAdults"
    '''
    save_path = '{}/{}'.format(output_folder, base_name)

    df = pd.DataFrame()

    for run in os.listdir(save_path):
        # for all runs with the base_name
        log_dir='{}/{}'.format(save_path,run)
        if os.path.isdir(log_dir):

            # TODO: if seed is input seed

            eval_run_df = evaluate_simulations_one_run(log_dir, simulation_name=simulation_name, blood_value=blood_value, daily=daily)

            if int(eval_run_df['Risk'].iloc[0]) > 0: # basiclly if values are not -1
                df=concatenate_tables(df,eval_run_df)

    df = sort_table(df,'Person')
    df = sort_table(df,'Seed')

    if save:
        save_df(df, base_name, simulation_name)

    df=df.round(4)
    return df


###################################################################################################################
################# Plots ##########################################################################################

def plot_one_day(single_day_data, day='2022-01-02', person=None):
    # Extract the 'BG' and 'insulin' data and the corresponding timestamp
    bg_values = single_day_data['BG']
    insulin_values = single_day_data['insulin']
    cgm_values = single_day_data['CGM']
    cho_values = single_day_data['CHO']

    timestamp = single_day_data.index  # Assuming the timestamp is the index

    # ---------------------------------------------------
    # Create a plot with two subplots sharing the same x-axis
    fig, ax1 = plt.subplots(figsize=(15, 6))

    # Highlight the BG values between 70 and 180 with a light green background
    ax1.fill_between(timestamp, 70, 180, color='lightgreen', alpha=0.3)

    # Plot 'BG' data as a line chart on the first subplot
    ax1.plot(timestamp, bg_values, linewidth=3, linestyle='-', color='b', label='BG')
    #ax1.plot(timestamp, bg_values, marker='o', linestyle='-', color='b', label='BG')
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Blood Glucose (BG)', color='b')

    # Plot 'CGM' data on the same plot
    ax1.plot(timestamp, cgm_values,linewidth=2, linestyle='--', color='g', label='CGM')
    #ax1.set_ylabel('CGM', color='g')

    # ---------------------------------------------------
    # Create a second y-axis for 'insulin'
    ax2 = ax1.twinx()

    # Plot 'insulin' data as a bar chart on the second subplot
    bar_width = 0.004
    ax2.bar(timestamp, insulin_values, color='r', alpha=0.5,width=bar_width, label='Insulin')
    ax2.set_ylabel('Insulin action', color='r', loc='top')
    ax2.set_ylim(0, 1)

    # ---------------------------------------------------
    # Create a second y-axis for 'insulin'
    ax3 = ax1.twinx()

    # Plot 'insulin' data as a bar chart on the second subplot
    bar_width = 0.004
    ax3.bar(timestamp, cho_values, color='black', alpha=0.5,width=bar_width, label='Carbs')
    ax3.set_ylim(0, 100)
    # Turn off the y-axis labels and tick marks
    # ax3.set_yticklabels([])

    ax3.set_ylabel('Carbs (100g)', color='black', loc='bottom')


    def custom_transform(x):
        return x / 100  # Scale the tick values from 0 to 1

    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{custom_transform(x):.1f}'))

    #ax3.spines.values()

    # ---------------------------------------------------


    # Customize the plot
    if person is None:
        plt.title('Blood Glucose and Insulin Data for {}'.format(day))
    else:
        plt.title('Blood Glucose and Insulin Data for {} from {} '.format(day, person))
    plt.grid(True)

    # Format the x-axis labels (adjust as needed)
    plt.xticks(rotation=45)

    # Create a single legend outside the figures
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines3, labels3 = ax3.get_legend_handles_labels()
    # Combine all the legend entries
    lines.extend(lines2)
    lines.extend(lines3)
    labels.extend(labels2)
    labels.extend(labels3)
    fig.legend(lines, labels, loc='upper left',bbox_to_anchor=(0.05, 0.925))


    # Show the plot
    plt.tight_layout()
    plt.show()


def load_and_plot_one_day(log_dir, simulation_file, day='2022-01-02'):
    one_day_sim_data = load_one_day(log_dir, simulation_file, day)

    person_start = log_dir.find("person=") + len("person=")
    person_end = log_dir.find(";", person_start)
    person = log_dir[person_start:person_end]

    plot_one_day(one_day_sim_data, day, person)



##########################################################################################################