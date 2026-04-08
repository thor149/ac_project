"""
Logistic Regression baseline model.
Predicts each output bit independently using a linear layer + sigmoid.
"""

import torch
import torch.nn as nn


class LogisticModel(nn.Module):
    """
    Logistic Regression for bit-level cipher prediction.
    Each output bit is predicted independently via a linear transform.
    """

    def __init__(self, input_size, output_size, **kwargs):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, x):
        return self.linear(x)

    def get_name(self):
        return "Logistic Regression"
