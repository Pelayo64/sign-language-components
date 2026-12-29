"""Script with the commands of the project. Run `python -m src.main --help`."""

import argparse
import os
import urllib.request
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.ablation.components import all_conditions, parse_condition
from src.ablation.video import ablate_video
from src.analysis.report import plot_preview, write_report
from src.config import config
from src.data.datasets import load_skeleton
from src.data.download import download_dataset
from src.data.extract import LANDMARKER_URL, ExtractionJob, extract_dataset
from src.data.index import ClipRecord, find_clips, parse_stem
from src.data.synthetic import generate_dataset
from src.experiment import Experiment, ExperimentRunner
from src.models.factory import MODALITIES


def _data_dir(args: argparse.Namespace) -> Path:
    """Chooses between the real and the synthetic dataset."""

    paths = config.paths
    return Path(paths.synthetic_dir if args.synthetic else paths.processed_dir)


def download(_: argparse.Namespace) -> None:
    """Downloads the cut version of LSA64 (1.5 GB)."""

    data = config.data
    n_videos = data.n_classes * data.n_signers * data.n_repetitions
    download_dataset(Path(config.paths.videos_dir), n_videos)


def extract(args: argparse.Namespace) -> None:
    """Extracts the keypoints and the RGB clips of LSA64."""

    model_path = Path(config.paths.landmarker_path)
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(LANDMARKER_URL, model_path)  # nosec B310

    template = ExtractionJob(
        video_path=Path(),
        output_dir=Path(config.paths.processed_dir),
        landmarker_path=model_path,
        n_frames=config.data.n_frames,
        clip_size=config.data.clip_size,
        crop_scale=config.data.crop_scale,
        save_frames=not args.no_frames,
    )
    rates = extract_dataset(Path(args.videos), template, args.workers)
    if rates:
        worst = sorted(rates, key=lambda stem: rates[stem])[:10]
        mean = np.mean(list(rates.values()))
        print(f"Frames with at least one hand detected: {mean:.1%}")
        print(
            "Worst clips:", ", ".join(f"{stem} ({rates[stem]:.0%})" for stem in worst)
        )


def synthetic(args: argparse.Namespace) -> None:
    """Generates the synthetic dataset used to validate the ablations."""

    data = config.data
    records = [
        ClipRecord(sign, signer, repetition)
        for sign, signer, repetition in product(
            range(1, data.n_classes + 1),
            range(1, data.n_signers + 1),
            range(1, data.n_repetitions + 1),
        )
    ]
    clip_size = data.clip_size if args.frames else None
    generate_dataset(
        Path(config.paths.synthetic_dir), records, data.n_frames, clip_size
    )


def preview(args: argparse.Namespace) -> None:
    """Saves a figure with a clip under every condition."""

    folder = _data_dir(args)
    record = parse_stem(args.clip) if args.clip else find_clips(folder, ".npz")[0]
    frames = np.load(folder / f"{record.stem}_frames.npy")
    skeleton = load_skeleton(folder, record)
    clips = {
        name: ablate_video(
            frames, skeleton, parse_condition(name), record.seed, config.video_ablation
        )
        for name in all_conditions()
    }
    plot_preview(clips, Path(config.paths.figures_dir) / f"preview_{record.stem}.png")


def run(args: argparse.Namespace) -> None:
    """Trains and tests the chosen experiments, skipping the finished ones."""

    settings = config
    if args.synthetic:  # never mix synthetic and real results
        paths = config.paths
        settings = replace(
            config,
            paths=replace(
                paths,
                results_dir=f"{paths.results_dir}/synthetic",
                weights_dir=f"{paths.weights_dir}/synthetic",
                figures_dir=f"{paths.figures_dir}/synthetic",
            ),
        )
    runner = ExperimentRunner(settings, _data_dir(args))
    grid = product([args.modality], args.conditions, args.folds, args.seeds)
    experiments = [Experiment(*values) for values in grid]
    for experiment in (progress := tqdm(experiments)):
        progress.set_description(experiment.name)
        runner.run(experiment)


def report(args: argparse.Namespace) -> None:
    """Writes the tables and the figures."""

    subfolder = "synthetic" if args.synthetic else ""
    paths = config.paths
    write_report(Path(paths.results_dir, subfolder), Path(paths.figures_dir, subfolder))


def build_parser() -> argparse.ArgumentParser:
    """Defines the commands and their options.

    Returns:
        Parser.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("download", help=download.__doc__)
    command.set_defaults(function=download)

    command = commands.add_parser("extract", help=extract.__doc__)
    command.add_argument("--videos", default=config.paths.videos_dir)
    command.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1)
    )
    command.add_argument("--no-frames", action="store_true", help="only keypoints")
    command.set_defaults(function=extract)

    command = commands.add_parser("synthetic", help=synthetic.__doc__)
    command.add_argument("--frames", action="store_true", help="also draw RGB frames")
    command.set_defaults(function=synthetic)

    command = commands.add_parser("preview", help=preview.__doc__)
    command.add_argument("--clip", help="name of the clip, such as 001_001_001")
    command.add_argument("--synthetic", action="store_true")
    command.set_defaults(function=preview)

    command = commands.add_parser("run", help=run.__doc__)
    command.add_argument("--modality", choices=MODALITIES, required=True)
    command.add_argument(
        "--conditions", nargs="+", choices=all_conditions(), default=all_conditions()
    )
    folds = range(config.data.n_folds)
    command.add_argument("--folds", nargs="+", type=int, choices=folds, default=folds)
    command.add_argument("--seeds", nargs="+", type=int, default=[0])
    command.add_argument("--synthetic", action="store_true")
    command.set_defaults(function=run)

    command = commands.add_parser("report", help=report.__doc__)
    command.add_argument("--synthetic", action="store_true")
    command.set_defaults(function=report)
    return parser


def main() -> None:
    """Runs the chosen command."""

    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
