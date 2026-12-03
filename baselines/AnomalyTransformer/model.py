"""
Anomaly Transformer (ICLR 2022), adapted for the CS313 group pipeline.

Core components follow the official thuml/Anomaly-Transformer implementation:
- Anomaly-Attention with Gaussian prior association
- Transformer encoder
- Association discrepancy outputs (series, prior)
The distance matrix is registered as a buffer instead of hard-coded .cuda(),
so the same implementation works on CPU and CUDA.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=True)

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        nn.init.kaiming_normal_(
            self.token_conv.weight, mode="fan_in", nonlinearity="leaky_relu"
        )

    def forward(self, x):
        # x: (batch, time, sensor)
        return self.token_conv(x.transpose(1, 2)).transpose(1, 2)


class DataEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


class AnomalyAttention(nn.Module):
    def __init__(
        self,
        win_size: int,
        mask_flag: bool = False,
        scale=None,
        attention_dropout: float = 0.0,
        output_attention: bool = True,
    ):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

        positions = torch.arange(win_size, dtype=torch.float32)
        distances = torch.abs(positions[:, None] - positions[None, :])
        self.register_buffer("distances", distances, persistent=True)

    def forward(self, queries, keys, values, sigma, attn_mask=None):
        # queries/keys/values: (B, L, heads, head_dim)
        batch, length, heads, head_dim = queries.shape
        scale = self.scale or (1.0 / math.sqrt(head_dim))

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag:
            if attn_mask is None:
                mask = torch.triu(
                    torch.ones(length, length, dtype=torch.bool, device=queries.device),
                    diagonal=1,
                )
                scores = scores.masked_fill(mask[None, None, :, :], -torch.inf)
            else:
                scores = scores.masked_fill(attn_mask, -torch.inf)

        attention = self.dropout(torch.softmax(scale * scores, dim=-1))

        sigma = sigma.transpose(1, 2)  # (B, heads, L)
        sigma = torch.sigmoid(sigma * 5.0) + 1e-5
        sigma = torch.pow(3.0, sigma) - 1.0
        sigma = sigma.unsqueeze(-1).expand(-1, -1, -1, length)

        distance = self.distances.to(device=queries.device, dtype=queries.dtype)
        distance = distance[None, None, :, :]
        prior = (
            1.0
            / (math.sqrt(2.0 * math.pi) * sigma)
            * torch.exp(-(distance ** 2) / (2.0 * sigma ** 2))
        )

        out = torch.einsum("bhls,bshd->blhd", attention, values)
        if self.output_attention:
            return out.contiguous(), attention, prior, sigma
        return out.contiguous(), None, None, sigma


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model: int, n_heads: int):
        super().__init__()
        d_keys = d_model // n_heads
        d_values = d_model // n_heads
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.sigma_projection = nn.Linear(d_model, n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask=None):
        batch, length, _ = queries.shape
        source_length = keys.shape[1]
        heads = self.n_heads

        q = self.query_projection(queries).view(batch, length, heads, -1)
        k = self.key_projection(keys).view(batch, source_length, heads, -1)
        v = self.value_projection(values).view(batch, source_length, heads, -1)
        sigma = self.sigma_projection(queries).view(batch, length, heads)

        out, series, prior, sigma = self.inner_attention(
            q, k, v, sigma, attn_mask
        )
        out = out.reshape(batch, length, -1)
        return self.out_projection(out), series, prior, sigma


class EncoderLayer(nn.Module):
    def __init__(
        self,
        attention,
        d_model: int,
        d_ff: int = None,
        dropout: float = 0.0,
        activation: str = "gelu",
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        new_x, series, prior, sigma = self.attention(
            x, x, x, attn_mask=attn_mask
        )
        x = self.norm1(x + self.dropout(new_x))
        y = self.dropout(self.activation(self.conv1(x.transpose(1, 2))))
        y = self.dropout(self.conv2(y).transpose(1, 2))
        return self.norm2(x + y), series, prior, sigma


class Encoder(nn.Module):
    def __init__(self, layers, norm_layer=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        series_list, prior_list, sigma_list = [], [], []
        for layer in self.layers:
            x, series, prior, sigma = layer(x, attn_mask=attn_mask)
            series_list.append(series)
            prior_list.append(prior)
            sigma_list.append(sigma)
        if self.norm is not None:
            x = self.norm(x)
        return x, series_list, prior_list, sigma_list


class AnomalyTransformer(nn.Module):
    def __init__(
        self,
        win_size: int,
        enc_in: int,
        c_out: int,
        d_model: int = 512,
        n_heads: int = 8,
        e_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.0,
        activation: str = "gelu",
        output_attention: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model phải chia hết cho n_heads")
        self.output_attention = output_attention
        self.embedding = DataEmbedding(enc_in, d_model, dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        AnomalyAttention(
                            win_size,
                            mask_flag=False,
                            attention_dropout=dropout,
                            output_attention=output_attention,
                        ),
                        d_model,
                        n_heads,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model),
        )
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x):
        # x: (batch, time, sensor)
        enc_out = self.embedding(x)
        enc_out, series, prior, sigmas = self.encoder(enc_out)
        output = self.projection(enc_out)
        if self.output_attention:
            return output, series, prior, sigmas
        return output
