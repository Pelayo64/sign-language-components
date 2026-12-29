"""Script to run the experiments of the study."""

from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import DataLoader, Dataset

from src.ablation.components import FULL, all_conditions
from src.analysis.report import plot_training
from src.analysis.runs import RETRAIN, TEST_ONLY, Run, run_filename, save_run
from src.config import Config
from src.data.datasets import PoseDataset, VideoDataset, build_loader
from src.data.index import ClipRecord, find_clips, signer_folds, split_records
from src.models.factory import build_model
from src.training.trainer import Trainer, load_weights, predict, set_seed


@dataclass(frozen=True)
class Experiment:
    """One model: its input, the components it sees, its test signers and its seed."""

    modality: str
    condition: str
    fold: int
    seed: int

    @property
    def name(self) -> str:
        """Name used for the weights and the training figure."""

        return f"{self.modality}_{self.condition}_fold{self.fold}_seed{self.seed}"


class ExperimentRunner:
    """Class to train the models and store their test predictions."""

    def __init__(self, config: Config, folder: Path, pretrained: bool = True) -> None:
        """Constructor of the class.

        Args:
            config: Project configuration.
            folder: Folder with the processed dataset.
            pretrained: Whether the video network starts from Kinetics-400.
        """

        self.config = config
        self.folder = folder
        self.pretrained = pretrained
        self.results_dir = Path(config.paths.results_dir)
        self.records = find_clips(folder, ".npz")
        self.folds = signer_folds(config.data.n_signers, config.data.n_folds)

    def _dataset(
        self, modality: str, records: list[ClipRecord], condition: str, augment: bool
    ) -> Dataset:
        """Creates the dataset of a split.

        Args:
            modality: Either "pose" or "video".
            records: Clips of the split.
            condition: Name of the condition.
            augment: Whether to apply data augmentation.

        Returns:
            Dataset.
        """

        if modality == "pose":
            return PoseDataset(self.folder, records, condition, augment)
        settings = self.config.video_ablation
        return VideoDataset(self.folder, records, condition, augment, settings)

    def _loader(self, experiment: Experiment, split: str, condition: str) -> DataLoader:
        """Creates the loader of a split.

        Args:
            experiment: Experiment to run.
            split: "train", "val" or "test".
            condition: Name of the condition, which may differ from the trained one.

        Returns:
            Data loader.
        """

        records = split_records(self.records, self.folds[experiment.fold])[split]
        is_train = split == "train"
        dataset = self._dataset(experiment.modality, records, condition, is_train)
        training_config = self.config.training(experiment.modality)
        return build_loader(dataset, training_config, is_train, experiment.seed)

    def _exists(self, experiment: Experiment, protocol: str, condition: str) -> bool:
        """Tells whether a run is already stored.

        Args:
            experiment: Experiment that trained the model.
            protocol: Either "retrain" or "test-only".
            condition: Condition used in the test.

        Returns:
            True if its file exists.
        """

        filename = run_filename(
            experiment.modality, protocol, condition, experiment.fold, experiment.seed
        )
        return (self.results_dir / filename).exists()

    def _weights_path(self, experiment: Experiment) -> Path:
        """Builds the path of the weights of an experiment.

        Args:
            experiment: Experiment that trained the model.

        Returns:
            Path of the ".pt" file.
        """

        return Path(self.config.paths.weights_dir) / f"{experiment.name}.pt"

    def run(self, experiment: Experiment) -> None:
        """Trains a model and stores its predictions, unless it was already done.

        The model trained with the full sign is also tested on the other conditions.

        Args:
            experiment: Experiment to run.
        """

        extra_tests = all_conditions() if experiment.condition == FULL else []
        pending = [
            condition
            for condition in extra_tests
            if not self._exists(experiment, TEST_ONLY, condition)
        ]
        is_trained = self._exists(experiment, RETRAIN, experiment.condition)
        lost_weights = not self._weights_path(experiment).exists()
        if not is_trained or (pending and lost_weights):
            self._train(experiment)
            self._test(experiment, RETRAIN, experiment.condition)
            pending = extra_tests  # so that every result comes from the same weights
        for condition in pending:
            self._test(experiment, TEST_ONLY, condition)

    def _train(self, experiment: Experiment) -> None:
        """Trains a model and saves its best weights.

        Args:
            experiment: Experiment to run.
        """

        set_seed(experiment.seed)
        model = build_model(experiment.modality, self.config, self.pretrained)
        trainer = Trainer(model, self.config.training(experiment.modality))
        trainer.fit(
            self._loader(experiment, "train", experiment.condition),
            self._loader(experiment, "val", experiment.condition),
            self._weights_path(experiment),
        )
        figures_dir = Path(self.config.paths.figures_dir)
        plot_training(
            trainer.history, figures_dir / "training" / f"{experiment.name}.png"
        )

    def _test(self, experiment: Experiment, protocol: str, condition: str) -> None:
        """Tests the saved weights of an experiment and stores the predictions.

        Args:
            experiment: Experiment that trained the model.
            protocol: Either "retrain" or "test-only".
            condition: Condition used in the test.
        """

        device = self.config.training(experiment.modality).device
        model = build_model(experiment.modality, self.config, pretrained=False)
        load_weights(model, self._weights_path(experiment), device)
        loader = self._loader(experiment, "test", condition)
        targets, predictions = predict(model.to(device), loader, device)
        run = Run(
            experiment.modality,
            protocol,
            condition,
            experiment.fold,
            experiment.seed,
            targets.tolist(),
            predictions.tolist(),
        )
        save_run(run, self.results_dir)
