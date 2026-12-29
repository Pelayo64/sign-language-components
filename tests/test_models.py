"""Tests of the datasets, the models and the training."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.config import Config, DataConfig, PathsConfig, TrainingConfig
from src.data.datasets import PoseDataset, VideoDataset
from src.data.index import find_clips
from src.data.skeleton import N_FEATURES
from src.experiment import Experiment, ExperimentRunner
from src.models.factory import build_model, build_optimizer
from tests.conftest import N_CLASSES, N_FRAMES


@pytest.fixture
def small_config(tmp_path: Path) -> Config:
    """Creates a configuration for the tiny dataset."""

    training = TrainingConfig(
        batch_size=8,
        epochs=2,
        learning_rate=1e-3,
        backbone_learning_rate=1e-3,
        patience=5,
        device="cpu",
    )
    return Config(
        paths=PathsConfig(
            weights_dir=str(tmp_path / "weights"),
            results_dir=str(tmp_path / "results"),
            figures_dir=str(tmp_path / "figures"),
        ),
        data=DataConfig(n_classes=N_CLASSES, n_signers=6, n_frames=N_FRAMES, n_folds=3),
        pose_training=training,
        video_training=replace(training, epochs=1),
    )


def test_pose_model_shapes_and_gradients(small_config: Config) -> None:
    """Checks the logits and that every parameter is trained."""

    model = build_model("pose", small_config)
    logits = model(torch.randn(3, N_FRAMES, N_FEATURES))
    assert logits.shape == (3, N_CLASSES)
    logits.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_pose_model_uses_the_order_of_the_frames(small_config: Config) -> None:
    """Checks that the position embedding makes the model sensitive to order."""

    model = build_model("pose", small_config).eval()
    clip = torch.randn(1, N_FRAMES, N_FEATURES)
    assert not torch.allclose(model(clip), model(clip.flip(1)), atol=1e-6)


def test_unknown_modality(small_config: Config) -> None:
    """Checks the validation of the modality."""

    with pytest.raises(ValueError):
        build_model("audio", small_config)


def test_optimizer_separates_the_head(small_config: Config) -> None:
    """Checks that the pretrained layers use their own learning rate."""

    config = replace(small_config.video_training, backbone_learning_rate=1e-5)
    model = build_model("video", small_config, pretrained=False)
    groups = build_optimizer(model, config).param_groups
    head, backbone = groups[0], groups[1]
    assert (head["lr"], backbone["lr"]) == (1e-3, 1e-5)
    assert len(head["params"]) == 2
    assert len(head["params"]) + len(backbone["params"]) == len(
        list(model.parameters())
    )


def test_datasets_return_model_inputs(dataset_dir: Path, small_config: Config) -> None:
    """Checks the dimensions of both modalities."""

    records = find_clips(dataset_dir, ".npz")
    features, label = PoseDataset(dataset_dir, records, "HLM", True)[0]
    assert features.shape == (N_FRAMES, N_FEATURES)
    assert label == 0
    settings = small_config.video_ablation
    clip, label = VideoDataset(dataset_dir, records, "HM", True, settings)[-1]
    assert clip.shape == (3, N_FRAMES, 144, 144)
    assert label == N_CLASSES - 1


def test_evaluation_data_is_deterministic(dataset_dir: Path) -> None:
    """Checks that without augmentation a clip never changes."""

    records = find_clips(dataset_dir, ".npz")
    dataset = PoseDataset(dataset_dir, records, "HLM-shuffled", False)
    assert torch.equal(dataset[3][0], dataset[3][0])


def test_pose_experiment_end_to_end(dataset_dir: Path, small_config: Config) -> None:
    """Checks training, both protocols, resuming and reproducibility."""

    runner = ExperimentRunner(small_config, dataset_dir)
    results = Path(small_config.paths.results_dir)
    experiment = Experiment("pose", "HLM", fold=0, seed=0)
    runner.run(experiment)
    files = {path.name: path.read_text(encoding="utf-8") for path in results.iterdir()}
    assert len(files) == 10  # 1 retrain + 9 test-only

    weights = Path(small_config.paths.weights_dir) / f"{experiment.name}.pt"
    modified = weights.stat().st_mtime_ns
    runner.run(experiment)
    assert weights.stat().st_mtime_ns == modified  # nothing is trained twice

    for path in results.iterdir():
        path.unlink()
    runner.run(experiment)
    assert files == {
        path.name: path.read_text(encoding="utf-8") for path in results.iterdir()
    }


def test_interrupted_experiment_without_weights(
    dataset_dir: Path, small_config: Config
) -> None:
    """Checks that a session that lost the weights before all the tests recovers."""

    runner = ExperimentRunner(small_config, dataset_dir)
    results = Path(small_config.paths.results_dir)
    experiment = Experiment("pose", "HLM", fold=0, seed=0)
    runner.run(experiment)
    weights = Path(small_config.paths.weights_dir) / f"{experiment.name}.pt"

    weights.unlink()
    runner.run(experiment)
    assert not weights.exists()  # everything was finished: nothing to repeat

    (results / "pose_test-only_LM_fold0_seed0.json").unlink()
    runner.run(experiment)
    assert weights.exists()
    assert len(list(results.iterdir())) == 10


def test_video_experiment_end_to_end(dataset_dir: Path, small_config: Config) -> None:
    """Checks that the video network trains on an ablated condition."""

    runner = ExperimentRunner(small_config, dataset_dir, pretrained=False)
    runner.run(Experiment("video", "LM", fold=1, seed=0))
    assert len(list(Path(small_config.paths.results_dir).iterdir())) == 1
