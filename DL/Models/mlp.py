import torch
import torch.nn as nn

class MLP(nn.Module):

    def __init__(
        self,
        input_size=8,
        hidden_size_1=64,
        hidden_size_2=32,
        dropout=0.2
    ):
        super().__init__()

        self.l1 = nn.Linear(input_size, hidden_size_1)
        self.l2 = nn.Linear(hidden_size_1, hidden_size_2)
        self.relu = nn.ReLU()
        self.l3 = nn.Linear(hidden_size_2, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.l1(x)
        x = self.relu(x)

        x = self.l2(x)
        x = self.relu(x)

        x = self.dropout(x)
        x = self.l3(x)

        return x