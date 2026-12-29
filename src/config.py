"""Script to define the configuration of the project."""

from dataclasses import dataclass, field
from typing import Literal

import torch


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem locations used by the project."""

    videos_dir: str = "data/lsa64_cut"
    processed_dir: str = "data/processed"
    synthetic_dir: str = "data/synthetic"
    landmarker_path: str = "data/holistic_landmarker.task"
    weights_dir: str = "weights"
    results_dir: str = "results"
    figures_dir: str = "images/results"


@dataclass(frozen=True)
class DataConfig:
    """Clip sampling and dataset layout."""

    n_classes: int = 64
    n_signers: int = 10
    n_repetitions: int = 5
    n_frames: int = 16  # frames sampled uniformly from every video
    clip_size: int = 288  # side of the stored square frames, in pixels
    crop_scale: float = 1.3  # side of the square divided by the height of the video
    n_folds: int = 5  # every fold tests on two signers never seen in training


@dataclass(frozen=True)
class VideoAblationConfig:
    """Sizes used to edit RGB frames, measured in shoulder widths."""

    hand_box_side: float = 1.0
    hand_mask_margin: float = 0.08
    fill_value: int = 127


@dataclass(frozen=True)
class PoseModelConfig:
    """Configuration of the keypoint Transformer."""

    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.2


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization and early-stopping settings of one modality."""

    batch_size: int
    epochs: int
    learning_rate: float  # of the new layers
    backbone_learning_rate: float  # of the pretrained layers
    patience: int
    weight_decay: float = 1e-2
    label_smoothing: float = 0.1
    delta: float = 1e-3
    n_workers: int = 0
    device: Literal["cuda", "cpu"] = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class Config:
    """Top-level project configuration."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    video_ablation: VideoAblationConfig = field(default_factory=VideoAblationConfig)
    pose_model: PoseModelConfig = field(default_factory=PoseModelConfig)
    pose_training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            batch_size=64,
            epochs=80,
            learning_rate=1e-3,
            backbone_learning_rate=1e-3,
            patience=12,
        )
    )
    video_training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            batch_size=16,
            epochs=20,
            learning_rate=1e-3,
            backbone_learning_rate=1e-4,
            patience=4,
            n_workers=4,
        )
    )

    def training(self, modality: str) -> TrainingConfig:
        """Returns the training settings of a modality.

        Args:
            modality: Either "pose" or "video".

        Returns:
            Training configuration.
        """

        return self.pose_training if modality == "pose" else self.video_training


config = Config()
