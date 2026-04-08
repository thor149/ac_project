"""
1D Convolutional Neural Network (CNN) model.
Treats bit vectors as 1D signals and applies convolutional feature extraction.
"""

import torch
import torch.nn as nn


class CNNModel(nn.Module):
    """
    1D CNN for cipher function learning.
    Architecture: Conv1D blocks -> Flatten -> FC layers -> Logits
    """

    def __init__(self, input_size, output_size, num_channels=None, **kwargs):
        super().__init__()

        if num_channels is None:
            num_channels = [64, 128, 256, 128]

        # Build conv layers
        conv_layers = []
        in_ch = 1
        for out_ch in num_channels:
            conv_layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
            ])
            in_ch = out_ch

        self.conv = nn.Sequential(*conv_layers)

        # FC classification head (outputs logits; sigmoid applied by loss)
        self.fc = nn.Sequential(
            nn.Linear(num_channels[-1] * input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, output_size),
        )

    def forward(self, x):
        # x: (batch, input_size) -> (batch, 1, input_size) for Conv1d
        x = x.unsqueeze(1)
        x = self.conv(x)
        # Flatten: (batch, channels, length) -> (batch, channels * length)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def get_name(self):
        return "CNN"
