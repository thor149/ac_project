"""
Mutual Information Neural Estimator (MINE).
Estimates the mutual information between plaintext and ciphertext.
Reference: Belghazi et al., "MINE: Mutual Information Neural Estimation" (ICML 2018)
"""

import torch
import torch.nn as nn
import numpy as np


class MINENetwork(nn.Module):
    """Statistics network T(x, y) for MINE estimation."""

    def __init__(self, input_size_x, input_size_y, hidden_size=256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size_x + input_size_y, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x, y):
        combined = torch.cat([x, y], dim=1)
        return self.network(combined)


class MINEEstimator:
    """
    MINE: Mutual Information Neural Estimator.
    Estimates I(X; Y) using the Donsker-Varadhan representation.
    """

    def __init__(self, input_size_x, input_size_y, hidden_size=256, lr=1e-3, device='cpu'):
        self.device = device
        self.network = MINENetwork(input_size_x, input_size_y, hidden_size).to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)
        self.mi_history = []

    def estimate(self, x, y, num_iterations=2000, batch_size=256):
        """
        Estimate mutual information I(X; Y).
        
        Args:
            x: (N, d_x) tensor of X samples
            y: (N, d_y) tensor of Y samples
            num_iterations: number of training iterations
            batch_size: batch size for training
            
        Returns:
            Estimated MI value (float)
        """
        x = torch.FloatTensor(x).to(self.device)
        y = torch.FloatTensor(y).to(self.device)
        N = x.shape[0]

        self.mi_history = []

        for i in range(num_iterations):
            # Sample batch of joint (x, y)
            idx = torch.randint(0, N, (batch_size,))
            x_batch = x[idx]
            y_batch = y[idx]

            # Sample marginal y (shuffle to break dependence)
            y_marginal_idx = torch.randint(0, N, (batch_size,))
            y_marginal = y[y_marginal_idx]

            # MINE objective: E[T(x,y)] - log(E[e^T(x,y_marginal)])
            t_joint    = self.network(x_batch, y_batch)
            t_marginal = self.network(x_batch, y_marginal)

            # Use log-sum-exp for numerical stability instead of
            # log(mean(exp(t))), which overflows at r=1 where T is large.
            # logsumexp(t, dim=0) - log(n)  ==  log(mean(exp(t)))
            log_mean_exp = (torch.logsumexp(t_marginal.squeeze(), dim=0)
                            - np.log(batch_size))

            # Donsker-Varadhan lower bound on MI
            mi_estimate = torch.mean(t_joint) - log_mean_exp

            # Loss is negative MI (we want to maximise)
            loss = -mi_estimate

            self.optimizer.zero_grad()
            loss.backward()
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=5.0)
            self.optimizer.step()

            self.mi_history.append(mi_estimate.item())

        # Return the average of the last 100 estimates for stability
        return np.mean(self.mi_history[-100:])

    def get_history(self):
        return self.mi_history
