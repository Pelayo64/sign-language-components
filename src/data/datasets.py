"""Script to define the PyTorch datasets of both modalities."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.ablation.components import parse_condition
from src.ablation.keypoints import ablate_keypoints
from src.ablation.video import ablate_video
from src.config import TrainingConfig, VideoAblationConfig
from src.data.index import ClipRecord
from src.data.skeleton import Skeleton, clean_joints, normalize, to_features

# Statistics of Kinetics-400, the dataset used to pretrain the video network
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)
# Larger than the 112 of Kinetics because the crop also shows more around the signer
VIDEO_INPUT_SIZE = 144


def load_skeleton(folder: Path, record: ClipRecord) -> Skeleton:
    """Reads the keypoints of a clip.

    Args:
        folder: Folder with the processed dataset.
        record: Clip to read.

    Returns:
        Clean skeleton, in fractions of the image side.
    """

    with np.load(folder / f"{record.stem}.npz") as file:
        return clean_joints(file["joints"])


def augment_skeleton(skeleton: Skeleton) -> Skeleton:
    """Applies a small random rotation, scale, shift and noise to a whole clip.

    Args:
        skeleton: Normalized skeleton.

    Returns:
        Augmented skeleton.
    """

    angle = (torch.rand(1).item() - 0.5) * np.deg2rad(20)
    scale = 1 + (torch.rand(1).item() - 0.5) * 0.2
    rotation = scale * np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    shift = 0.05 * torch.randn(1, 1, 2).numpy()
    noise = 0.01 * torch.randn(skeleton.joints.shape).numpy()
    joints = skeleton.joints @ rotation.T + shift + noise
    return Skeleton(joints.astype(np.float32), skeleton.present)


class PoseDataset(Dataset):
    """Keypoint sequences, loaded in memory."""

    def __init__(
        self, folder: Path, records: list[ClipRecord], condition: str, augment: bool
    ) -> None:
        """Constructor of the class.

        Args:
            folder: Folder with the processed dataset.
            records: Clips of the split.
            condition: Name of the condition to apply.
            augment: Whether to apply data augmentation.
        """

        self.records = records
        self.condition = parse_condition(condition)
        self.augment = augment
        self.skeletons = [normalize(load_skeleton(folder, item)) for item in records]

    def __len__(self) -> int:
        """Returns the number of clips."""

        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Returns a clip.

        Args:
            index: Position of the clip.

        Returns:
            Features [T, N_FEATURES] and class index.
        """

        record, skeleton = self.records[index], self.skeletons[index]
        if self.augment:
            skeleton = augment_skeleton(skeleton)
        skeleton = ablate_keypoints(skeleton, self.condition, record.seed)
        return torch.from_numpy(to_features(skeleton)), record.label


def augment_clip(clip: torch.Tensor, padding: int = 8) -> torch.Tensor:
    """Applies the same random shift and brightness to all the frames.

    Args:
        clip: Values between 0 and 1. Dimensions: [3, T, S, S].
        padding: Maximum shift in pixels.

    Returns:
        Augmented clip with the same dimensions.
    """

    size = clip.shape[-1]
    padded = torch.nn.functional.pad(clip, (padding,) * 4)
    top, left = torch.randint(0, 2 * padding + 1, (2,)).tolist()
    brightness = 0.8 + 0.4 * torch.rand(1)
    shifted = padded[..., top : top + size, left : left + size]
    return (shifted * brightness).clamp(0, 1)


class VideoDataset(Dataset):
    """RGB clips, read from disk when they are needed."""

    def __init__(
        self,
        folder: Path,
        records: list[ClipRecord],
        condition: str,
        augment: bool,
        settings: VideoAblationConfig,
    ) -> None:
        """Constructor of the class.

        Args:
            folder: Folder with the processed dataset.
            records: Clips of the split.
            condition: Name of the condition to apply.
            augment: Whether to apply data augmentation.
            settings: Sizes of the RGB edits.
        """

        self.folder = folder
        self.records = records
        self.condition = parse_condition(condition)
        self.augment = augment
        self.settings = settings
        self.mean = torch.tensor(KINETICS_MEAN).view(3, 1, 1, 1)
        self.std = torch.tensor(KINETICS_STD).view(3, 1, 1, 1)

    def __len__(self) -> int:
        """Returns the number of clips."""

        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Returns a clip.

        Args:
            index: Position of the clip.

        Returns:
            Normalized clip [3, T, 144, 144] and class index.
        """

        record = self.records[index]
        frames = np.load(self.folder / f"{record.stem}_frames.npy")
        skeleton = load_skeleton(self.folder, record)
        frames = ablate_video(
            frames, skeleton, self.condition, record.seed, self.settings
        )
        shape = (VIDEO_INPUT_SIZE, VIDEO_INPUT_SIZE)
        small = [
            cv2.resize(item, shape, interpolation=cv2.INTER_AREA) for item in frames
        ]
        clip = torch.from_numpy(np.stack(small)).permute(3, 0, 1, 2).float() / 255
        if self.augment:
            clip = augment_clip(clip)
        return (clip - self.mean) / self.std, record.label


def build_loader(
    dataset: Dataset, training_config: TrainingConfig, shuffle: bool, seed: int
) -> DataLoader:
    """Creates a data loader whose order depends only on the seed.

    Args:
        dataset: Dataset to load.
        training_config: Batch size and number of workers.
        shuffle: Whether to shuffle the clips.
        seed: Seed of the order.

    Returns:
        Data loader.
    """

    return DataLoader(
        dataset,
        batch_size=training_config.batch_size,
        shuffle=shuffle,
        num_workers=training_config.n_workers,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=training_config.device == "cuda",
        persistent_workers=training_config.n_workers > 0,
    )
