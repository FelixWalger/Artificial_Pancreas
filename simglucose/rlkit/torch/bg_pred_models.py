import torch.nn as nn
import torch


class LSTMMany2Many(nn.Module):
    """
    LSTMMany2Many model class for many-to-many sequence prediction using LSTM network.

    Parameters:
    -----------
    input_dim : int
        The number of expected features in the input x.
    output_dim : int
        The number of output features.
    pred_window : int
        The number of time steps to predict ahead in the future.
    lstm_hidden_size : int, optional (default=200)
        The number of features in the hidden state of the LSTM cell.
    lstm_num_layers : int, optional (default=3)
        The number of LSTM layers stacked on top of each other_old.
    lstm_dropout : float, optional (default=0.2)
        The probability of dropout to be applied to the output of each LSTM layer.
    bidirectional : bool, optional (default=False)
        A boolean indicating whether to use a bidirectional LSTM or not.
    device : str, optional (default='cpu')
        A string indicating which device to use for training and inference ('cpu' or 'cuda').
    """
    def __init__(self, input_dim, output_dim, pred_window, lstm_hidden_size=200, lstm_num_layers=3, lstm_dropout=0.2,
                 bidirectional=False, device='cpu'):
        super(LSTMMany2Many, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_size=lstm_hidden_size, num_layers=lstm_num_layers, dropout=lstm_dropout,
                            batch_first=True)

        self.dense_layers = nn.Sequential(
            nn.Linear(lstm_hidden_size, 100),
            nn.ReLU(),
            nn.BatchNorm1d(100),
            nn.Dropout(0.2),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.BatchNorm1d(50),
            nn.Linear(50, output_dim * pred_window)
        )

        self.device = device

    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        out = self.dense_layers(hn.squeeze(0))

        return out


class BiLSTMMany2Many(nn.Module):
    """
    BiLSTMMany2Many model class for many-to-many sequence prediction using Bi-directional LSTM network.

    Parameters:
    -----------
    input_dim : int
        The number of expected features in the input x.
    output_dim : int
        The number of output features.
    pred_window : int
        The number of time steps to predict ahead in the future.
    lstm_hidden_size : int, optional (default=200)
        The number of features in the hidden state of the LSTM cell.
    lstm_num_layers : int, optional (default=3)
        The number of LSTM layers stacked on top of each other_old.
    lstm_dropout : float, optional (default=0.2)
        The probability of dropout to be applied to the output of each LSTM layer.
    bidirectional : bool, optional (default=False)
        A boolean indicating whether to use a bidirectional LSTM or not.
    device : str, optional (default='cpu')
        A string indicating which device to use for training and inference ('cpu' or 'cuda').

    """

    def __init__(self, input_dim, output_dim, pred_window, bidirectional, lstm_hidden_size=200, lstm_num_layers=3,
                lstm_dropout=0.2, device='cpu'):
        super(BiLSTMMany2Many, self).__init__()
        self.bidirectional = bidirectional
        if self.bidirectional:
            self.D = 2
        else:
            self.D = 1
        self.lstm = nn.LSTM(input_dim, hidden_size=lstm_hidden_size, num_layers=lstm_num_layers, dropout=lstm_dropout,
                            batch_first=True, bidirectional=self.bidirectional) # input/ouput: (batch_dim, seq_dim, feature_dim)
        self.fc1 = nn.Linear(lstm_hidden_size*self.D, 100)
        self.fc2 = nn.ReLU()
        self.fc3 = nn.BatchNorm1d(100)
        self.fc4 = nn.Dropout(0.2)
        self.fc5 = nn.Linear(100, 50)
        self.fc6 = nn.ReLU()
        self.fc7 = nn.BatchNorm1d(50)
        self.fc8 = nn.Linear(50, output_dim*pred_window)
        self.device = device

    def forward(self, x):

        h0 = torch.zeros(self.lstm.num_layers*self.D, x.size(0), self.lstm.hidden_size, dtype=torch.float64).to(self.device).requires_grad_() # Initialize hidden state with zeros
        c0 = torch.zeros(self.lstm.num_layers*self.D, x.size(0), self.lstm.hidden_size, dtype=torch.float64).to(self.device).requires_grad_() # Initialize cell state with zeros
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach())) # detach: creates a tensor that does not require grad
        out = self.fc1(out[:, -1, :])
        out = self.fc2(out)
        out = self.fc3(out)
        out = self.fc4(out)
        out = self.fc5(out)
        out = self.fc6(out)
        out = self.fc7(out)
        out = self.fc8(out)
        return out