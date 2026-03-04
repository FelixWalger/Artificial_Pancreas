import plotly.graph_objects as go
import joblib
from sklearn.preprocessing import MinMaxScaler


def plot_sim_data_from_file(path_to_file, title=None, scaling=False, remove_init_period=True):
    fig = go.Figure()

    with open(path_to_file, 'rb') as f:
        data_frame = joblib.load(f)

    if remove_init_period:
        data_frame = data_frame[289:]

    if scaling:
        data_frame[data_frame.columns] = MinMaxScaler().fit_transform(data_frame[data_frame.columns])

    fig.add_trace(go.Scatter(x=data_frame.index, y=data_frame["BG"], name="BG"))
    fig.add_trace(go.Scatter(x=data_frame.index, y=data_frame["insulin"], name="insulin"))
    fig.add_trace(go.Scatter(x=data_frame.index, y=data_frame["CHO"], name="CHO"))

    if title:
        title = title
    else:
        title = path_to_file.split("/")[-2]

    fig.update_layout(
        title=title
    )
    fig.show()


def plot_sim_data_from_df(data_frame, title=None, scaling=False, remove_init_period=True):
    fig = go.Figure()

    if remove_init_period:
        data_frame = data_frame[289:]

    if scaling:
        data_frame[data_frame.columns] = MinMaxScaler().fit_transform(data_frame[data_frame.columns])

    fig.add_trace(go.Scatter(x=data_frame.index, y=data_frame["BG"], name="BG"))
    fig.add_trace(go.Scatter(x=data_frame.index, y=data_frame["insulin"], name="insulin"))
    fig.add_trace(go.Scatter(x=data_frame.index, y=data_frame["CHO"], name="CHO"))

    if title:
        title = title

    fig.update_layout(
        title=title
    )
    fig.show()

