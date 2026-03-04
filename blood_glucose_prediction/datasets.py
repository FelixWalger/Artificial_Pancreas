import torch
from torch.utils.data import TensorDataset
import random


class WindowDatasetMany2Many(TensorDataset):
# Create documentation for this class
    """
    This class creates a dataset with a sliding window over a tensor.
    The dataset is partitioned into parts, where each part has consecutive timesteps.
    The window is shifted for each part.
    The dataset is shuffled by shuffling the indices of the dataset, not the data itself.
    """
    def __init__(self, X, Y, window, pred_window, shuffle=False):
        """
        Args:
            X (list of tensors): List of datasets (each with consecutive timesteps)
            Y (list of tensors): Same timestamps as X (no shift)
            window (int): Window size
            pred_window (int): Prediction window size
            shuffle (bool): Shuffle data
        """
        assert all(x.shape[0] == y.shape[0] for x, y in zip(X,Y))
        self.X = X  # List of datasets (each with consecutive timesteps)
        self.Y = Y # Same timestamps as X (no shift)
        self.window = window
        self.pred_window = pred_window
        self.data_lengths = [x.shape[0] - self.window - self.pred_window + 1 for x in self.X]
        self.length = sum([l for l in self.data_lengths])
        # Summed length of previous dataset parts (including current index)
        self.summed_data_length_incl = [sum([l for l in self.data_lengths[:i+1]]) for i in range(len(X))]
        # Summed length of previous dataset parts (excluding current index)
        self.summed_data_length_excl = [sum([l for l in self.data_lengths[:i]]) for i in range(len(X))]
        # Random array for shuffle
        self.shuffle = shuffle
        random_list = list(range(self.length))
        random.shuffle(random_list)
        self.index_shuffle = random_list

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (x, y) where x is a tensor with shape (window) and y is a tensor with shape (pred_window)
        """
        if self.shuffle: index = self.index_shuffle[index]  # Shuffle data by assigning new index
        data_part_index = 0  # Index of dataset part
        while self.summed_data_length_incl[data_part_index] <= index: data_part_index += 1

        data_index = index - self.summed_data_length_excl[data_part_index]  # index in dataset part

        x = self.X[data_part_index][data_index:data_index+self.window]
        # Set y as timewindow following the x timewindow with no common timestamp
        y = self.Y[data_part_index][data_index+self.window:data_index+self.window+self.pred_window]

        return (x,y)

    def __len__(self):
        return self.length