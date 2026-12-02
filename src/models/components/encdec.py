"""Encoder architectures for VPQ.

All encoders map observations to logits of shape (batch, |W|):
  - MLPEncDec: for 1D inputs (fading channel vectors, Eve position)
  - FourierMLPEncDec: MLP with Fourier positional encoding for low-dim inputs
  - TransformerEncDec: for 2D inputs (RA maps)
"""

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(
        self, d_model: int, learn_pe: bool = True, dropout: float = 0.1, max_len: int = 5000
    ):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        if learn_pe:
            self.pe = nn.Parameter(torch.randn(1, max_len, d_model))
        else:
            position = torch.arange(max_len).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
            pe = torch.zeros(1, max_len, d_model)
            pe[0, :, 0::2] = torch.sin(position * div_term)
            pe[0, :, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Arguments:
            x: Tensor, shape ``[batch_size, seq_len, embedding_dim]``
        """
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class BaseEncDec(nn.Module):
    def __init__(self, in_size: tuple[int, int], out_dim: int):
        super().__init__()
        self.in_size = in_size
        self.out_dim = out_dim


class MLPEncDec(BaseEncDec):
    def __init__(
        self,
        in_size: tuple[int, int],
        out_dim: int,
        num_layers: int = 4,
        hidden_size: int = 1024,
        batch_norm: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__(in_size, out_dim)
        assert in_size[0] == 1, "MLPEncDec only supports 1D input."
        self.mlp = nn.ModuleList()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        for i in range(num_layers):
            if i == 0:
                self.mlp.append(nn.Linear(in_size[1], hidden_size))
                self.mlp.append(nn.Dropout(dropout))
            else:
                self.mlp.append(nn.Linear(hidden_size, hidden_size))
                self.mlp.append(nn.Dropout(dropout))
            if batch_norm:
                self.mlp.append(nn.BatchNorm1d(hidden_size))
            self.mlp.append(nn.ReLU())
        self.linear_out = nn.Linear(hidden_size, out_dim)
        self._init_params()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, dim_in)
        if x.ndim > 2:
            x = rearrange(x, "b r c -> (b r) c")
        for layer in self.mlp:
            x = layer(x)
        x = self.linear_out(x)
        return x

    def _init_params(self):
        nn.init.xavier_uniform_(self.linear_out.weight)
        nn.init.zeros_(self.linear_out.bias)


class FourierMLPEncDec(BaseEncDec):
    """MLP with Fourier positional encoding for low-dimensional inputs.

    Maps input x ∈ R^d to [x, sin(2^0 π x), cos(2^0 π x), ..., sin(2^{L-1} π x), cos(2^{L-1} π x)]
    before feeding into an MLP. This helps the network learn high-frequency spatial patterns
    from low-dimensional inputs (e.g., 2D position coordinates).

    Reference: Tancik et al., "Fourier Features Let Networks Learn High Frequency Functions
    in Low Dimensional Domains," NeurIPS 2020.
    """

    def __init__(
        self,
        in_size: tuple[int, int],
        out_dim: int,
        num_layers: int = 4,
        hidden_size: int = 1024,
        batch_norm: bool = False,
        dropout: float = 0.1,
        num_fourier_levels: int = 10,
    ):
        # Fourier encoding expands d dims to d * (2L + 1) dims
        d_in = in_size[1]
        d_fourier = d_in * (2 * num_fourier_levels + 1)
        super().__init__(in_size, out_dim)
        assert in_size[0] == 1, "FourierMLPEncDec only supports 1D input."

        self.num_fourier_levels = num_fourier_levels
        # Register frequencies as buffer (not a parameter)
        freqs = torch.pi * (2.0 ** torch.arange(num_fourier_levels).float())
        self.register_buffer("freqs", freqs)

        self.mlp = nn.ModuleList()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        for i in range(num_layers):
            d = d_fourier if i == 0 else hidden_size
            self.mlp.append(nn.Linear(d, hidden_size))
            self.mlp.append(nn.Dropout(dropout))
            if batch_norm:
                self.mlp.append(nn.BatchNorm1d(hidden_size))
            self.mlp.append(nn.ReLU())
        self.linear_out = nn.Linear(hidden_size, out_dim)
        self._init_params()

    def fourier_encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, d) → (batch, d * (2L + 1))
        # freqs: (L,)
        # x_proj: (batch, d, L)
        x_proj = x.unsqueeze(-1) * self.freqs
        return torch.cat([x, x_proj.sin().flatten(-2), x_proj.cos().flatten(-2)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim > 2:
            x = rearrange(x, "b r c -> (b r) c")
        x = self.fourier_encode(x)
        for layer in self.mlp:
            x = layer(x)
        x = self.linear_out(x)
        return x

    def _init_params(self):
        nn.init.xavier_uniform_(self.linear_out.weight)
        nn.init.zeros_(self.linear_out.bias)


class TransformerEncDec(BaseEncDec):
    def __init__(
        self,
        in_size: tuple[int, int],
        out_dim: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_layers: int,
        learn_pe: bool = False,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__(in_size, out_dim)
        self.d_model = d_model
        self.pos_encoder = PositionalEncoding(d_model, learn_pe=learn_pe, dropout=dropout)
        self.linear_in = nn.Linear(in_size[1], d_model)
        tf_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation=activation,
        )
        self.tf = nn.TransformerEncoder(
            tf_layers,
            num_layers=num_layers,
        )
        self.linear_out = nn.Linear(d_model, out_dim)
        self._init_params()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, range, angle)
        x = self.linear_in(x)

        if x.shape[-2] < self.out_dim:
            x = F.pad(x, (0, 0, 0, self.out_dim - x.shape[-2]), mode="constant", value=0)

        x = self.pos_encoder(x)
        x = self.tf(x)
        x = x.mean(dim=-2)
        x = self.linear_out(x)
        return x

    def _init_params(self):
        nn.init.xavier_uniform_(self.linear_out.weight)
        nn.init.zeros_(self.linear_out.bias)
