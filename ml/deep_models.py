#!/usr/bin/env python3
"""
deep_models.py -- CNN/LSTM/Transformer classifiers over flow-feature vectors.
Since flow features here are a fixed-length tabular vector (not a raw packet
sequence), each model treats the feature vector as a length-F "sequence" of
1 channel, which is a standard, honest way to apply these architectures to
tabular data without pretending we have packet-level sequences. If a per-
packet time series (e.g. packet-length sequence over the first N packets)
becomes available in a later dataset revision, extend the feature extractor
to emit it and swap the input shape here -- these models are agnostic to that.
"""
import torch
import torch.nn as nn


class CNN1DClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(8),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8, 128), nn.ReLU(),
                                 nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):  # x: (batch, input_dim)
        x = x.unsqueeze(1)  # -> (batch, 1, input_dim)
        return self.fc(self.net(x))


class LSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=2,
                             batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):  # x: (batch, input_dim) -> (batch, seq=input_dim, feat=1)
        x = x.unsqueeze(-1)
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])


class TransformerClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, d_model=32, nhead=4, layers=2):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, input_dim, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                dim_feedforward=64, dropout=0.1,
                                                batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):  # x: (batch, input_dim)
        x = x.unsqueeze(-1)               # (batch, seq, 1)
        x = self.input_proj(x) + self.pos_embedding
        x = self.encoder(x)
        pooled = x.mean(dim=1)
        return self.fc(pooled)
