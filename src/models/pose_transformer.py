"""Script to define the Transformer that classifies keypoint sequences."""

import torch
from torch import nn

from src.config import PoseModelConfig


class PoseTransformer(nn.Module):
    """Transformer encoder with one token per frame and a [CLS] token, like a ViT."""

    def __init__(
        self,
        n_features: int,
        n_frames: int,
        n_classes: int,
        model_config: PoseModelConfig,
    ) -> None:
        """Constructor of the class.

        Args:
            n_features: Number of features per frame.
            n_frames: Number of frames per clip.
            n_classes: Number of output classes.
            model_config: Size of the Transformer.
        """

        super().__init__()
        d_model = model_config.d_model
        self.embedding = nn.Linear(n_features, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position = nn.Parameter(torch.zeros(1, n_frames + 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model,
            model_config.n_heads,
            model_config.dim_feedforward,
            model_config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, model_config.n_layers, enable_nested_tensor=False
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Keypoint features. Dimensions: [B, T, n_features].

        Returns:
            Logits. Dimensions: [B, n_classes].
        """

        tokens = self.embedding(x)
        cls_token = self.cls_token.expand(len(x), -1, -1)
        tokens = torch.cat([cls_token, tokens], dim=1) + self.position
        return self.classifier(self.encoder(tokens)[:, 0])
