import torch
from torch.utils.data import TensorDataset, DataLoader

import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader


def create_dataset(X, y):
    """
    Convert features and labels into PyTorch tensors
    and create a TensorDataset.
    """

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    y_tensor = y_tensor.reshape(-1, 1)

    dataset = TensorDataset(X_tensor, y_tensor)

    return dataset

def create_dataloader(dataset, batch_size=64, shuffle=False):
    """
    Create a DataLoader to load data in batches.
    """
    dataloader = DataLoader(dataset=dataset,batch_size=batch_size,shuffle=shuffle)
    return dataloader

