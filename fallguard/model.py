"""Architecture equivalent to the reference spatial projection + temporal Transformer."""
import math
import torch
from torch import nn


class Position(nn.Module):
    def __init__(self, width=128, maximum=120):
        super().__init__()
        table = torch.zeros(maximum, width)
        positions = torch.arange(maximum).float()[:, None]
        divisor = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000)/width))
        table[:, 0::2], table[:, 1::2] = torch.sin(positions*divisor), torch.cos(positions*divisor)
        self.register_buffer('pe', table[None])
        self.dropout = nn.Dropout(.15)

    def forward(self, x):
        return self.dropout(x+self.pe[:, :x.shape[1]])


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Sequential(nn.Linear(51, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(.15))
        self.pos_encoder = Position()
        layer = nn.TransformerEncoderLayer(128, 4, 256, .15, activation='relu', batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.15), nn.Linear(64, 10))

    def forward(self, x):
        x = x.flatten(2)
        return self.classifier(self.transformer_encoder(self.pos_encoder(self.input_projection(x))).mean(1))
