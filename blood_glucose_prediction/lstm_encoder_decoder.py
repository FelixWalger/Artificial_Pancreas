import numpy as np
import random
from tqdm import trange

import torch
import torch.nn as nn
from torch import optim
from icecream import ic


class lstm_encoder(nn.Module):
    ''' Encodes time-series sequence '''

    def __init__(self, input_size, hidden_size, num_layers=1, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
        '''
        Args:
            input_size (int):     the number of features in the input X
            hidden_size (int):    the number of features in the hidden state h
            num_layers (int):     number of recurrent layers (i.e., 2 means there are 2 stacked LSTMs)
        '''

        super(lstm_encoder, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.device = device

        # define LSTM layer
        self.lstm = nn.LSTM(input_size=self.input_size, hidden_size=self.hidden_size,
                            num_layers=self.num_layers, batch_first=True)

    def forward(self, x_input):
        # create documentation for this function
        '''
        Args:
            x_input:               input of shape (seq_len, # in batch, input_size)

        : Returns:
            lstm_out, hidden:     lstm_out gives all the hidden states in the sequence;
                                      hidden gives the hidden state and cell state for the last
                                      element in the sequence
        '''

        h0 = torch.zeros(self.lstm.num_layers, x_input.size(0), self.lstm.hidden_size).to(self.device).double().requires_grad_()  # Initialize hidden state with zeros
        c0 = torch.zeros(self.lstm.num_layers, x_input.size(0), self.lstm.hidden_size).to(self.device).double().requires_grad_()  # Initialize cell state with zeros

        #lstm_out, self.hidden = self.lstm(x_input.view(x_input.shape[0], x_input.shape[1], self.input_size))
        lstm_out, hidden_layer = self.lstm(x_input, (h0.detach(), c0.detach()))

        return lstm_out, hidden_layer

    def init_hidden(self, batch_size):
        '''
        Initialize hidden state

        Args:
            batch_size:    x_input.shape[1]
        Returns:
            zeroed hidden state and cell state
        '''

        return (torch.zeros(self.num_layers, batch_size, self.hidden_size),
                torch.zeros(self.num_layers, batch_size, self.hidden_size))


class lstm_decoder(nn.Module):
    ''' Decodes hidden state output by encoder '''

    def __init__(self, input_size, hidden_size, output_size, num_layers=1, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
        '''
        Args:
            input_size:     the number of features in the input X
            hidden_size:    the number of features in the hidden state h
            num_layers:     number of recurrent layers (i.e., 2 means there are 2 stacked LSTMs)
        '''

        super(lstm_decoder, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.device = device

        self.lstm = nn.LSTM(input_size=self.input_size, hidden_size=self.hidden_size,
                            num_layers=self.num_layers, batch_first=True)
        self.linear = nn.Linear(self.hidden_size, self.output_size)

    def forward(self, x_input, encoder_hidden_states):
        '''
        Args:
            x_input:                    should be 2D (batch_size, input_size)
            encoder_hidden_states:      hidden states
        Returns:
            output, hidden:            output gives all the hidden states in the sequence;
        :                                   hidden gives the hidden state and cell state for the last
        :                                   element in the sequence

        '''

        lstm_out, hidden_layer = self.lstm(x_input.unsqueeze(1), encoder_hidden_states)
        output = self.linear(lstm_out.squeeze(1))

        return output, hidden_layer


class lstm_seq2seq(nn.Module):
    ''' train LSTM encoder-decoder and make predictions '''

    def __init__(self,
                 encoder_input_size,  # number of features in the encoder
                 encoder_hidden_size,  # size of the encoder hidden layer
                 encoder_num_layers,  # number of layers in encoder
                 decoder_input_size,  # number of features in the decoder
                 decoder_hidden_size,  # size of the decoder hidden layer
                 decoder_num_layers,  # number of layers in decoder
                 pred_horizon,
                 batch_size,
                 output_size, # output size
                 training_prediction='recursive',
                 teacher_forcing_ratio=0.5,
                 learning_rate=0.01,
                 dynamic_tf=False,
                 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):

        '''
        Args:
            input_size:     the number of expected features in the input X
            hidden_size:    the number of features in the hidden state h
        '''

        super(lstm_seq2seq, self).__init__()

        self.encoder_input_size = encoder_input_size
        self.encoder_hidden_size = encoder_hidden_size
        self.encoder_num_layers = encoder_num_layers
        self.decoder_input_size = decoder_input_size
        self.decoder_hidden_size = decoder_hidden_size
        self.decoder_num_layers = decoder_num_layers
        self.pred_horizon = pred_horizon
        self.batch_size = batch_size
        self.training_prediction = training_prediction
        self.teacher_forcing_ratio = teacher_forcing_ratio
        self.learning_rate = learning_rate
        self.dynamic_tf = dynamic_tf
        self.device = device
        self.output_size = output_size

        self.encoder = lstm_encoder(input_size=self.encoder_input_size, hidden_size=self.encoder_hidden_size, num_layers=self.encoder_num_layers)
        self.decoder = lstm_decoder(input_size=self.decoder_input_size, hidden_size=self.decoder_hidden_size, output_size=self.output_size, num_layers=self.decoder_num_layers)

    def forward(self, x_input, y_input):
        outputs = torch.zeros(x_input.shape[0], self.pred_horizon, self.output_size).double().to(self.device)

        encoder_output, encoder_hidden = self.encoder(x_input)
         
        decoder_input = x_input[:, -1, 0].unsqueeze(1) # Mismatch between input and output size can be tricky, when the output is on another position, make sure that it's passed with first argument
        decoder_hidden = encoder_hidden
        
        if self.training_prediction == 'recursive':
            # predict recursively
            for t in range(self.pred_horizon):
                decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden)
                outputs[:, t, :] = decoder_output
                # outputs[t] = decoder_output
                decoder_input = decoder_output

        if self.training_prediction == 'teacher_forcing':
            # use teacher forcing
            if random.random() < self.teacher_forcing_ratio:
                for t in range(self.pred_horizon):
                    decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden)
                    outputs[:, t, :] = decoder_output
                    # outputs[t] = decoder_output
                    decoder_input = y_input[:, t, :]
                    # decoder_input = target_batch[t, :, :]

            # predict recursively
            else:
                for t in range(self.pred_horizon):
                    decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden)
                    outputs[:, t, :] = decoder_output
                    # outputs[t] = decoder_output
                    decoder_input = decoder_output

        if self.training_prediction == 'mixed_teacher_forcing':
            # predict using mixed teacher forcing
            for t in range(self.pred_horizon):
                decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden)
                outputs[:, t, :] = decoder_output

                # predict with teacher forcing
                if random.random() < self.teacher_forcing_ratio:
                    decoder_input = y_input[:, t, :]

                # predict recursively
                else:
                    decoder_input = decoder_output

        return outputs, decoder_hidden