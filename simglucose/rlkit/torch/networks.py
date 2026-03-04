"""
General networks for pytorch.

Algorithm-specific networks go else-where
"""


from collections import OrderedDict
import torch
from torch.autograd import Variable
from torch import nn as nn
from torch.nn import functional as F
import math
import torch.utils.checkpoint as cp

from rlkit.policies.base import Policy
from rlkit.torch import pytorch_util as ptu
from rlkit.torch.core import PyTorchModule
from rlkit.torch.data_management.normalizer import TorchFixedNormalizer
from rlkit.torch.modules import LayerNorm


def identity(x):
    return x


class SimpleCNNQ(PyTorchModule):
    """
    Baseline 1D-CNN for Deep Q Network
    TODO" this architecture isn't necessarily any good for glucose
    """
    def __init__(self, input_size, output_size, device, init_w=3e-3):
        self.save_init_params(locals())
        super().__init__()
        self.channel_size = input_size[0]
        self.signal_length = input_size[1]
        self.convolution = nn.Sequential(OrderedDict([
            ('conv1_1', nn.Conv1d(in_channels=self.channel_size, out_channels=32, kernel_size=3)),
            ('bn1_1', nn.BatchNorm1d(num_features=32)),
            ('relu1_1', nn.ReLU()),
            ('conv1_2', nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3)),
            ('bn1_2', nn.BatchNorm1d(num_features=32)),
            ('relu1_2', nn.ReLU()),
            ('maxpool1', nn.MaxPool1d(kernel_size=2)),

            ('conv2_1', nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3)),
            ('bn2_1', nn.BatchNorm1d(num_features=64)),
            ('relu2_1', nn.ReLU()),
            ('conv2_2', nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3)),
            ('bn2_2', nn.BatchNorm1d(num_features=64)),
            ('relu2_2', nn.ReLU()),
            ('maxpool2', nn.MaxPool1d(kernel_size=2))
        ]))

        feature_size = self.determine_feature_size(input_size)

        self.dense = nn.Sequential(OrderedDict([
            ('fc', nn.Linear(in_features=feature_size, out_features=512)),
            ('bn_d', nn.BatchNorm1d(num_features=512)),
            ('relu_d', nn.ReLU()),
            ('dropout', nn.Dropout(p=0.2))
        ]))

        self.last_fc = nn.Linear(512, output_size)
        self.last_fc.weight.data.uniform_(-init_w, init_w)
        self.last_fc.bias.data.uniform_(-init_w, init_w)

        self.action_size = output_size
        self.device = device

    def determine_feature_size(self, input_size):
        with torch.no_grad():
            fake_input = Variable(torch.randn(input_size)[None, :, :])
            fake_out = self.convolution(fake_input)
        return fake_out.view(-1).shape[0]

    def forward(self, input, action_input=None):
        if action_input is not None:
            input = input.reshape((-1, self.channel_size-1, self.signal_length))
            action_stack = tuple(action_input.flatten() for _ in range(self.signal_length))
            action_stack = torch.stack(action_stack).transpose(0, 1)[:, None, :]
            input = torch.cat((action_stack, input), dim=1)
        else:
            input = input.reshape((-1, self.channel_size, self.signal_length))
        feat = self.convolution(input)
        feat = feat.view(input.size(0), -1)
        feat = self.dense(feat)
        return self.last_fc(feat)


class FancyCNNQ(PyTorchModule):
    """
    Slightly-less Baseline 1D-CNN for Deep Q network
    TODO: this architecture isn't necessarily any good for glucose
    """
    def __init__(self, input_size, output_size, device, init_w=3e-3):
        self.save_init_params(locals())
        super(FancyCNNQ, self).__init__()
        self.channel_size = input_size[0]
        self.signal_length = input_size[1]
        self.convolution = nn.Sequential(OrderedDict([
            ('conv1_1', nn.Conv1d(in_channels=self.channel_size, out_channels=32, kernel_size=7, stride=2, padding=3)),
            ('bn1_1', nn.BatchNorm1d(num_features=32)),
            ('relu1_1', nn.ReLU()),
            ('maxpool1', nn.MaxPool1d(kernel_size=3, stride=2, padding=1)),
            ('conv1_2', nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3)),
            ('bn1_2', nn.BatchNorm1d(num_features=32)),
            ('relu1_2', nn.ReLU()),
            ('maxpool2', nn.MaxPool1d(kernel_size=2)),

            ('conv2_1', nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3)),
            ('bn2_1', nn.BatchNorm1d(num_features=64)),
            ('relu2_1', nn.ReLU()),
            ('conv2_2', nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3)),
            ('bn2_2', nn.BatchNorm1d(num_features=64)),
            ('relu2_2', nn.ReLU()),
            ('maxpool3', nn.MaxPool1d(kernel_size=2)),

            ('conv3_1', nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3)),
            ('bn3_1', nn.BatchNorm1d(num_features=128)),
            ('relu3_1', nn.ReLU()),
            ('conv3_2', nn.Conv1d(in_channels=128, out_channels=128, kernel_size=3)),
            ('bn3_2', nn.BatchNorm1d(num_features=128)),
            ('relu3_2', nn.ReLU()),
            ('maxpool4', nn.MaxPool1d(kernel_size=2))
        ]))

        feature_size = self.determine_feature_size(input_size)

        self.dense = nn.Sequential(OrderedDict([
            ('fc', nn.Linear(in_features=feature_size, out_features=256)),
            ('bn_d', nn.BatchNorm1d(num_features=256)),
            ('relu_d', nn.ReLU()),
            ('dropout', nn.Dropout(p=0.2))
        ]))

        self.last_fc = nn.Linear(256, output_size)
        self.last_fc.weight.data.uniform_(-init_w, init_w)
        self.last_fc.bias.data.uniform_(-init_w, init_w)

        self.action_size = output_size
        self.device = device

    def determine_feature_size(self, input_size):
        with torch.no_grad():
            fake_input = Variable(torch.randn(input_size)[None, :, :])
            fake_out = self.convolution(fake_input)
        return fake_out.view(-1).shape[0]

    def forward(self, input, action_input=None):
        if action_input is not None:
            input = input.reshape((-1, self.channel_size-1, self.signal_length))
            action_stack = tuple(action_input.flatten() for _ in range(self.signal_length))
            action_stack = torch.stack(action_stack).transpose(0, 1)[:, None, :]
            input = torch.cat((action_stack, input), dim=1)
        else:
            input = input.reshape((-1, self.channel_size, self.signal_length))
        feat = self.convolution(input)
        feat = feat.view(input.size(0), -1)
        feat = self.dense(feat)
        return self.last_fc(feat)


class SimpleGRUQ(PyTorchModule):
    """
    Baseline 1D-GRU for Deep Q network
    TODO: this architecture isn't necessarily any good for glucose
    """
    def __init__(self, input_size, output_size, device, hidden_size=128, num_layers=1, init_w=3e-3, dilation=False):
        self.save_init_params(locals())
        super().__init__()
        self.channel_size = input_size[0]
        self.signal_length = input_size[1]
        if dilation:
            self.features = DRNN(input_size=self.channel_size,
                                 hidden_size=hidden_size, num_layers=num_layers,
                                 batch_first=True, device=device)
            print("DRNN")
        else:
            self.features = nn.GRU(input_size=self.channel_size,
                                   hidden_size=hidden_size, num_layers=num_layers,
                                   batch_first=True)
            print("GRU")
        self.last_fc = nn.Linear(hidden_size, output_size)
        self.last_fc.weight.data.uniform_(-init_w, init_w)
        self.last_fc.bias.data.uniform_(-init_w, init_w)

        self.action_size = output_size
        self.device = device

    def forward(self, input, action_input=None):
        if action_input is not None:
            input = input.reshape(-1, self.channel_size-1, self.signal_length).permute(0, 2, 1)
            action_stack = tuple(action_input.flatten() for _ in range(self.signal_length))
            action_stack = torch.stack(action_stack).transpose(0, 1)[:, :, None].float()
            input = torch.cat((action_stack, input), dim=2)
        else:
            input = input.reshape(-1, self.channel_size, self.signal_length).permute(0, 2, 1)
        h, _ = self.features(input)
        feat = h[:, -1, :]

        #print(f"feat shape: {feat.shape}")
        #print(f"feat shape: {type(feat)}")
        #print(f"elf.last_fc content: {self.last_fc(feat).to(torch.device('cpu'))}")
        return self.last_fc(feat)


class Mlp(PyTorchModule):
    def __init__(
            self,
            hidden_sizes,
            output_size,
            input_size,
            init_w=3e-3,
            hidden_activation=F.relu,
            output_activation=identity,
            hidden_init=ptu.fanin_init,
            b_init_value=0.1,
            layer_norm=False,
            layer_norm_kwargs=None,
            device='cpu'
    ):
        self.save_init_params(locals())
        super().__init__()

        if layer_norm_kwargs is None:
            layer_norm_kwargs = dict()

        self.input_size = input_size
        self.output_size = output_size
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.layer_norm = layer_norm
        self.fcs = []
        self.layer_norms= []
        self.device = device
        in_size = input_size

        for i, next_size in enumerate(hidden_sizes):
            fc = nn.Linear(in_size, next_size)
            in_size = next_size
            hidden_init(fc.weight)
            fc.bias.data.fill_(b_init_value)
            self.__setattr__("fc{}".format(i), fc)
            self.fcs.append(fc)

            if self.layer_norm:
                ln = LayerNorm(next_size)
                self.__setattr__("layer_norm{}".format(i), ln)
                self.layer_norms.append(ln)

        self.last_fc = nn.Linear(in_size, output_size)
        self.last_fc.weight.data.uniform_(-init_w, init_w)
        self.last_fc.bias.data.uniform_(-init_w, init_w)

    def forward(self, input, return_preactivations=False):
        h = input
        for i, fc in enumerate(self.fcs):
            h = fc(h)
            if self.layer_norm and i < len(self.fcs) - 1:
                h = self.layer_norms[i](h)
            h = self.hidden_activation(h)
        preactivation = self.last_fc(h)
        output = self.output_activation(preactivation)
        if return_preactivations:
            return output, preactivation
        else:
            return output


class FlattenMlp(Mlp):
    """
    Flatten inputs along dimension 1 and then pass through MLP.
    """

    def forward(self, *inputs, **kwargs):
        flat_inputs = torch.cat(inputs, dim=1)
        return super().forward(flat_inputs, **kwargs)


class DRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, device, dropout=0, cell_type='GRU', batch_first=False):
        super(DRNN, self).__init__()

        self.dilations = [2 ** i for i in range(num_layers)]
        self.cell_type = cell_type
        self.batch_first = batch_first
        self.hidden_size = hidden_size
        self.device = device
        layers = []
        if self.cell_type == "GRU":
            cell = nn.GRU
        elif self.cell_type == "RNN":
            cell = nn.RNN
        elif self.cell_type == "LSTM":
            cell = nn.LSTM
        else:
            raise NotImplementedError

        for i in range(num_layers):
            if i == 0:
                c = cell(input_size, hidden_size, dropout=dropout)
            else:
                c = cell(hidden_size, hidden_size, dropout=dropout)
            layers.append(c)
        self.cells = nn.Sequential(*layers)

    def forward(self, inputs, hidden=None):
        if self.batch_first:
            inputs = inputs.transpose(0, 1)
        outputs = []
        for i, (cell, dilation) in enumerate(zip(self.cells, self.dilations)):
            if hidden is None:
                inputs, _ = self.drnn_layer(cell, inputs, dilation)
            else:
                inputs, hidden[i] = self.drnn_layer(cell, inputs, dilation, hidden[i])

            outputs.append(inputs[-dilation:])

        if self.batch_first:
            inputs = inputs.transpose(0, 1)
        
        return inputs, outputs

    def drnn_layer(self, cell, inputs, rate, hidden=None):
        n_steps = len(inputs)
        batch_size = inputs[0].size(0)
        hidden_size = cell.hidden_size

        inputs, _ = self._pad_inputs(inputs, n_steps, rate)
        dilated_inputs = self._prepare_inputs(inputs, rate)

        if hidden is None:
            dilated_outputs, hidden = self._apply_cell(dilated_inputs, cell, batch_size, rate, hidden_size)
        else:
            hidden = self._prepare_inputs(hidden, rate)
            dilated_outputs, hidden = self._apply_cell(dilated_inputs, cell, batch_size, rate, hidden_size, hidden=hidden)

        splitted_outputs = self._split_outputs(dilated_outputs, rate)
        outputs = self._unpad_outputs(splitted_outputs, n_steps)

        return outputs, hidden

    def _apply_cell(self, dilated_inputs, cell, batch_size, rate, hidden_size, hidden=None):
        if hidden is None:
            if self.cell_type == 'LSTM':
                c, m = self.init_hidden(batch_size * rate, hidden_size)
                hidden = (c.unsqueeze(0), m.unsqueeze(0))
            else:
                hidden = self.init_hidden(batch_size * rate, hidden_size).unsqueeze(0)

        dilated_outputs, hidden = cell(dilated_inputs, hidden)

        return dilated_outputs, hidden

    def _unpad_outputs(self, splitted_outputs, n_steps):
        return splitted_outputs[:n_steps]

    def _split_outputs(self, dilated_outputs, rate):
        batchsize = dilated_outputs.size(1) // rate

        blocks = [dilated_outputs[:, i * batchsize: (i + 1) * batchsize, :] for i in range(rate)]

        interleaved = torch.stack((blocks)).transpose(1, 0).contiguous()
        interleaved = interleaved.view(dilated_outputs.size(0) * rate,
                                       batchsize,
                                       dilated_outputs.size(2))
        return interleaved

    def _pad_inputs(self, inputs, n_steps, rate):
        is_even = (n_steps % rate) == 0

        if not is_even:
            dilated_steps = n_steps // rate + 1

            zeros_ = torch.zeros(dilated_steps * rate - inputs.size(0),
                                 inputs.size(1),
                                 inputs.size(2), device=self.device)

            inputs = torch.cat((inputs, zeros_))
        else:
            dilated_steps = n_steps // rate

        return inputs, dilated_steps

    def _prepare_inputs(self, inputs, rate):
        dilated_inputs = torch.cat([inputs[j::rate, :, :] for j in range(rate)], 1)
        return dilated_inputs

    def init_hidden(self, batch_size, hidden_dim):
        hidden = torch.zeros(batch_size, hidden_dim, device=self.device)
        if self.cell_type == "LSTM":
            memory = torch.zeros(batch_size, hidden_dim, device=self.device)
            return (hidden, memory)
        else:
            return hidden
