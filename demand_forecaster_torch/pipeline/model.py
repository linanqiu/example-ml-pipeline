"""LSTM-based demand forecasting model.

Multi-layer LSTM with dropout for sequence-to-one regression,
predicting future demand from historical feature windows.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DemandLSTM(nn.Module):
    """Stacked LSTM for demand forecasting.

    Takes input of shape (batch_size, seq_len, n_features) and produces
    a scalar demand prediction per sequence.
    """

    def __init__(self, input_size: int, hidden_sizes=[128, 64], dropout: float = 0.3):
        super().__init__()
        self.hidden_sizes = hidden_sizes

        self.lstm_layers = nn.ModuleList()
        prev_size = input_size
        for hidden_size in hidden_sizes:
            self.lstm_layers.append(
                nn.LSTM(prev_size, hidden_size, batch_first=True)
            )
            prev_size = hidden_size

        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(hidden_sizes[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through stacked LSTMs.

        Args:
            x: Input tensor of shape (batch_size, seq_len, n_features).

        Returns:
            Predictions of shape (batch_size,).
        """
        h = x
        for lstm in self.lstm_layers:
            h, _ = lstm(h)
            h = self.dropout(h)

        last_hidden = h[:, -1, :]
        output = self.output_layer(last_hidden)
        return output.squeeze(-1)
