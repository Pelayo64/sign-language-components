"""Script to create the model of each modality and its optimizer."""

import torch
from torch import nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from src.config import Config, TrainingConfig
from src.data.skeleton import N_FEATURES
from src.models.pose_transformer import PoseTransformer

MODALITIES = ("pose", "video")


def build_video_network(n_classes: int, pretrained: bool) -> nn.Module:
    """Creates an R(2+1)D-18 with a new classification layer.

    Args:
        n_classes: Number of output classes.
        pretrained: Whether to load the Kinetics-400 weights.

    Returns:
        Video network. Its input dimensions are [B, 3, T, H, W].
    """

    weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
    network = r2plus1d_18(weights=weights)
    network.fc = nn.Linear(network.fc.in_features, n_classes)
    return network


def build_model(modality: str, config: Config, pretrained: bool = True) -> nn.Module:
    """Creates the model of a modality.

    Args:
        modality: Either "pose" or "video".
        config: Project configuration.
        pretrained: Whether the video network starts from Kinetics-400.

    Returns:
        Model.

    Raises:
        ValueError: If the modality is unknown.
    """

    if modality not in MODALITIES:
        raise ValueError(f"Unknown modality '{modality}'.")
    if modality == "video":
        return build_video_network(config.data.n_classes, pretrained)
    return PoseTransformer(
        N_FEATURES, config.data.n_frames, config.data.n_classes, config.pose_model
    )


def build_optimizer(
    model: nn.Module, training_config: TrainingConfig
) -> torch.optim.Optimizer:
    """Creates an optimizer with a smaller step for the pretrained layers.

    Args:
        model: Model to train.
        training_config: Learning rates and weight decay.

    Returns:
        AdamW optimizer.
    """

    head: list[nn.Parameter] = []
    backbone: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        is_head = name.startswith(("fc.", "classifier."))
        (head if is_head else backbone).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": head, "lr": training_config.learning_rate},
            {"params": backbone, "lr": training_config.backbone_learning_rate},
        ],
        weight_decay=training_config.weight_decay,
    )
