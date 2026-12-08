
import torch
import torch.nn as nn


class FeatureTokenizer(nn.Module):

    def __init__(self, n_features, d_token):
        super().__init__()

        self.weight = nn.Parameter(
            torch.randn(n_features, d_token)
        )

        self.bias = nn.Parameter(
            torch.zeros(n_features, d_token)
        )

    def forward(self, x):
        x = x.unsqueeze(-1)
        return x * self.weight + self.bias


class FTTransformer(nn.Module):

    def __init__(
        self,
        n_features=8,
        d_token=32,
        n_heads=4,
        n_layers=2,
        d_ffn=64,
        dropout=0.1
    ):
        super().__init__()

        self.tokenizer = FeatureTokenizer(
            n_features,
            d_token
        )

        self.cls_token = nn.Parameter(
            torch.randn(1, 1, d_token)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_ffn,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )

        self.norm = nn.LayerNorm(d_token)

        self.head = nn.Linear(d_token, 1)

    def forward(self, x):

        x = self.tokenizer(x)

        cls_token = self.cls_token.expand(
            x.size(0), -1, -1
        )

        x = torch.cat(
            [cls_token, x],
            dim=1
        )

        x = self.transformer(x)

        x = self.norm(x[:, 0])

        return self.head(x)
