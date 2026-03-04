import torch.nn as nn
import torch.nn.functional as F
import torch

#device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



class LSTMMany2Many(nn.Module):
    def __init__(self, input_dim, output_dim, pred_window, lstm_hidden_size=200, lstm_num_layers=3, lstm_dropout=0.2, bidirectional=False, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
        super(LSTMMany2Many, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_size=lstm_hidden_size, num_layers=lstm_num_layers, dropout=lstm_dropout, batch_first=True) # input/ouput: (batch_dim, seq_dim, feature_dim)
        
        self.dense_layers = nn.Sequential(
            nn.Linear(lstm_hidden_size, 100),
            nn.ReLU(),
            nn.BatchNorm1d(100),
            nn.Dropout(0.2),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.BatchNorm1d(50),
            nn.Linear(50, output_dim*pred_window)
        )
        
        
        #self.fc1 = nn.Linear(lstm_hidden_size, 100)
        #self.fc2 = nn.ReLU()
        #self.fc3 = nn.BatchNorm1d(100)
        #self.fc4 = nn.Dropout(0.1)
        #self.fc5 = nn.Linear(100, 50)
        #self.fc6 = nn.ReLU()
        #self.fc7 = nn.BatchNorm1d(50)
        #self.fc8 = nn.Linear(50, output_dim*pred_window)
        
        self.device = device


    def forward(self, x):

        #h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size, dtype=torch.float64).to(self.device).requires_grad_() # Initialize hidden state with zeros
        #c0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size, dtype=torch.float64).to(self.device).requires_grad_() # Initialize cell state with zeros
        #out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach())) # detach: creates a tensor that does not require grad
        
        out, (hn, cn) = self.lstm(x)
        out = self.dense_layers(hn.squeeze(0))
        
        #out = self.fc1(out[:,-1,:])
        #out = self.fc1(hn.squeeze(0))
        #out = self.fc2(out)
        #out = self.fc3(out)
        #out = self.fc4(out)
        #out = self.fc5(out)
        #out = self.fc6(out)
        #out = self.fc7(out)
        #out = self.fc8(out)
        return out

class BiLSTMMany2Many(nn.Module):
    def __init__(self, input_dim, output_dim, pred_window, bidirectional, lstm_hidden_size=200, lstm_num_layers=3, lstm_dropout=0.2, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
        super(BiLSTMMany2Many, self).__init__()
        self.bidirectional = bidirectional
        if self.bidirectional:
            self.D = 2
        else:
            self.D = 1
        self.lstm = nn.LSTM(input_dim, hidden_size=lstm_hidden_size, num_layers=lstm_num_layers, dropout=lstm_dropout, batch_first=True, bidirectional=self.bidirectional) # input/ouput: (batch_dim, seq_dim, feature_dim)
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
        #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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


class CnnLstmMany2ManyBig(nn.Module):
    def __init__(self, input_dim, output_dim, pred_window, lstm_hidden_size=200, lstm_num_layers=3, lstm_dropout=0.2, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
        super(CnnLstmMany2ManyBig, self).__init__()

        self.conv1 = nn.Conv1d(input_dim, 8, kernel_size=12, padding=0)
        self.mp1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(8, 16, kernel_size=4, padding=0)
        self.mp2 = nn.MaxPool1d(kernel_size=2)
        self.conv3 = nn.Conv1d(16, 32, kernel_size=2, padding=0)
        self.mp3 = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(32, hidden_size=lstm_hidden_size, num_layers=lstm_num_layers, dropout=lstm_dropout, batch_first=True) # input/ouput: (batch_dim, seq_dim, feature_dim)
        self.fc1 = nn.Linear(lstm_hidden_size, 100)
        self.fc2 = nn.ReLU()
        self.fc3 = nn.BatchNorm1d(100)
        self.fc4 = nn.Dropout(0.2)
        self.fc5 = nn.Linear(100, 50)
        self.fc6 = nn.ReLU()
        self.fc7 = nn.BatchNorm1d(50)
        self.fc8 = nn.Linear(50, output_dim*pred_window)
        self.device = device

    def forward(self, x):
        h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size, dtype=torch.float64).to(self.device).requires_grad_() # Initialize hidden state with zeros
        c0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size, dtype=torch.float64).to(self.device).requires_grad_() # Initialize cell state with zeros
        out = self.conv1(x.transpose(1, 2))
        out = self.mp1(out)
        out = self.conv2(out)
        out = self.mp2(out)
        out = self.conv3(out)
        out = self.mp3(out)
        out = out.transpose(1, 2) # max pool + transpose to match different dimensions of LSTM layer
        out, (hn, cn) = self.lstm(out, (h0.detach(), c0.detach())) # detach: creates a tensor that does not require grad
        out = self.fc1(out[:, -1, :])
        out = self.fc2(out)
        out = self.fc3(out)
        out = self.fc4(out)
        out = self.fc5(out)
        out = self.fc6(out)
        out = self.fc7(out)
        out = self.fc8(out)
        return out

class CnnLstmMany2Many(nn.Module):
    def __init__(self, input_dim, output_dim, pred_window, lstm_hidden_size=200, lstm_num_layers=3, lstm_dropout=0.2, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
        super(CnnLstmMany2Many, self).__init__()

        self.conv1 = nn.Conv1d(input_dim, 8, kernel_size=48, padding=0)
        self.mp1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(8, 16, kernel_size=24, padding=0)
        self.mp2 = nn.MaxPool1d(kernel_size=2)
        self.conv3 = nn.Conv1d(16, 32, kernel_size=12, padding=0)
        self.mp3 = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(32, hidden_size=lstm_hidden_size, num_layers=lstm_num_layers, dropout=lstm_dropout, batch_first=True) # input/ouput: (batch_dim, seq_dim, feature_dim)
        self.fc1 = nn.Linear(lstm_hidden_size, 100)
        self.fc2 = nn.ReLU()
        self.fc3 = nn.BatchNorm1d(100)
        self.fc4 = nn.Dropout(0.2)
        self.fc5 = nn.Linear(100, 50)
        self.fc6 = nn.ReLU()
        self.fc7 = nn.BatchNorm1d(50)
        self.fc8 = nn.Linear(50, output_dim*pred_window)
        self.device = device

    def forward(self, x):
        h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size, dtype=torch.float64).to(self.device).requires_grad_() # Initialize hidden state with zeros
        c0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size, dtype=torch.float64).to(self.device).requires_grad_() # Initialize cell state with zeros
        out = self.conv1(x.transpose(1, 2))
        out = self.mp1(out)
        out = self.conv2(out)
        out = self.mp2(out)
        out = self.conv3(out)
        out = self.mp3(out).transpose(1, 2) # max pool + transpose to match different dimensions of LSTM layer
        out, (hn, cn) = self.lstm(out, (h0.detach(), c0.detach())) # detach: creates a tensor that does not require grad
        out = self.fc1(out[:, -1, :])
        out = self.fc2(out)
        out = self.fc3(out)
        out = self.fc4(out)
        out = self.fc5(out)
        out = self.fc6(out)
        out = self.fc7(out)
        out = self.fc8(out)
        return out
