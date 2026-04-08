"""
Multi-Layer Perceptron (MLP) model.
Deep feedforward network with BatchNorm and Dropout for cipher prediction.
"""

import torch
import torch.nn as nn


class MLPModel(nn.Module):
    """
    Multi-Layer Perceptron for cipher function learning.
    Architecture: Input -> [Linear -> BatchNorm -> ReLU -> Dropout] x N -> Output -> Sigmoid
    """

    def __init__(self, input_size, output_size, hidden_sizes=None, dropout=0.1, **kwargs):
        super().__init__()
        
        if hidden_sizes is None:
            # Default architecture: progressively wider then narrower
            hidden_sizes = [256, 512, 512, 256]
        
        layers = []
        prev_size = input_size
        
        for h_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, h_size),
                nn.BatchNorm1d(h_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_size = h_size
        
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    def get_name(self):
        return "MLP"
