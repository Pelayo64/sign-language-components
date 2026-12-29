# What does a model need to see to recognise a sign?

Final project of Computer Vision II. We study which components of a sign (**handshape**, **location** and **movement**) a model relies on, and whether the answer changes when it sees **RGB video** or only **hand and body keypoints**.

Every component is removed separately from the input. With 3 components there are 8 possible subsets, so the contribution of each one can be measured exactly with Shapley values.

![Every condition applied to a synthetic sign](docs/ablations_preview.png)

*Conditions are named after the components they keep: H (handshape), L (location), M (movement).*

## Results

Accuracy on signers never seen in training (mean ± standard deviation over 5 folds, 3 seeds each). Every model is trained and tested with the same components.

| Kept components | Keypoints (%) | Video (%) |
|---|---|---|
| `HLM` (full sign) | 98.3 ± 1.6 | in progress |
| `HM` (no location) | 98.3 ± 1.3 | in progress |
| `HL` (no movement) | 88.8 ± 1.9 | in progress |
| `LM` (no handshape) | 85.2 ± 3.3 | in progress |
| `H` | 82.8 ± 2.2 | in progress |
| `M` | 63.1 ± 1.9 | in progress |
| `L` | 47.2 ± 3.6 | in progress |
| `none` | 3.1 ± 0.1 | in progress |
| `HLM-shuffled` | 97.7 ± 1.3 | in progress |

For keypoints, **handshape contributes the most** (Shapley value of 43.8 accuracy points), followed by movement (32.1) and location (19.4). Location is informative on its own but redundant when the other two are present. All the numbers are in [`results/`](results).

## Documentation

The step-by-step explanation is in Spanish, in [`docs/guia/`](docs/guia):

| Document | Content |
|---|---|
| [Guía técnica](docs/guia/GUIA_TECNICA.md) | How everything works: data, ablations, both architectures, training, Shapley values and what each file does |
| [Informe](docs/guia/INFORME.md) | Results, sanity checks, problems found, how to run it on the server and limitations |

## Installation

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required. The project was written for Windows and Linux; on Windows, PyTorch is installed with CUDA 13.0 (for a GTX 10xx or older GPU, change `cu130` to `cu126` in `pyproject.toml`).

```bash
uv sync
uv run python -c "import torch; print(torch.cuda.is_available())"
```

On a Linux server without a display, MediaPipe also needs `apt-get install libegl1 libgles2`. Without administrator permissions, use the script of the next section.

### Everything on a GPU server

`scripts/server.sh` installs the project (including the graphics libraries, without root), downloads the data and trains. Every step can be interrupted and repeated, so run it inside `tmux`:

```bash
bash scripts/server.sh setup
bash scripts/server.sh data
bash scripts/server.sh pose
bash scripts/server.sh time-video   # one model, to estimate the total time
bash scripts/server.sh video
bash scripts/server.sh report
```

## Data

1. Download the **cut** version of [LSA64](https://facundoq.github.io/datasets/lsa64) (1.5 GB) to `data/lsa64_cut/`. The command resumes interrupted downloads and checks the file.
2. Extract the keypoints and the small RGB clips. The MediaPipe model (14 MB) is downloaded automatically, the process can be interrupted and resumed, and it needs about 15 GB of disk.

```bash
uv run python -m src.main download
uv run python -m src.main extract
uv run python -m src.main preview --clip 001_001_001
```

LSA64 has a CC BY-NC-SA 4.0 license and is not included in this repository.

## Usage

```bash
# Keypoint Transformer: 9 conditions x 5 folds x 3 seeds
uv run python -m src.main run --modality pose --seeds 0 1 2

# R(2+1)D-18 pretrained on Kinetics-400: 9 conditions x 5 folds
uv run python -m src.main run --modality video

# Tables (results/) and figures (images/results/)
uv run python -m src.main report
```

Finished experiments are skipped, so the commands can be stopped and launched again. Use `--conditions`, `--folds` and `--seeds` to run only a part.

### Sanity check without LSA64

A synthetic dataset where each class is a known combination of 4 handshapes, 4 locations and 4 movements checks that every ablation removes only its component:

```bash
uv run python -m src.main synthetic
uv run python -m src.main run --modality pose --folds 0 --synthetic
uv run python -m src.main report --synthetic
```

Results of this check (keypoint model, one fold, one seed) are in `docs/synthetic/`: every subset of components stays within 1.5 points of the expected accuracy.

## Models

| | Keypoints | Video |
|---|---|---|
| Input | 16 frames x 100 features | 16 frames of 144 x 144 pixels |
| Architecture | Transformer encoder: 3 layers, 4 heads, width 128, [CLS] token | R(2+1)D-18 with a new classification layer |
| Parameters | 0.42 M | 31.3 M |
| Initialization | From scratch | Kinetics-400 |

## Limitations

- Removing movement also removes the changes of handshape and location during the sign.
- In video, removing location also removes the background, which differs between signs 1-23 and 24-64.
- No condition hides whether a sign uses one or two hands, so `none` can be above chance.
- The dataset has 10 signers: differences of a few points between conditions may be noise.

## Runtimes

| Step | Time | Machine |
|---|---|---|
| Tests | about 1 min | 4-core CPU |
| One keypoint model (1,920 training clips) | 2.5 min | 1 CPU thread |
| Download | about 1 min | |
| Keypoint extraction (3,200 videos) | about 20 min | 4-core CPU |
| 135 keypoint models | about 30 min | 16 GB slice of an NVIDIA H200 |
| One video model | 29 min | 16 GB slice of an NVIDIA H200 |

## Reproducibility

- Seeds are fixed for the weights, the order of the batches and the augmentation. Results are identical between runs on the same CPU; small differences are expected on GPU.
- Test signers never appear in training or validation (5 folds, 2 signers each).
- Every run stores its predictions in `results/*.json`, and all the tables are computed from them.

## Quality checks

```bash
make lint   # isort, Black, Bandit, Mypy, Flake8, Ruff, Complexipy and Pylint
make test
```

## Structure

```text
src/
├── config.py            # All the settings
├── main.py              # Commands
├── experiment.py        # Trains and tests one experiment
├── data/
│   ├── index.py         # File names and signer-independent folds
│   ├── download.py      # Downloads LSA64
│   ├── extract.py       # Videos -> keypoints and RGB clips
│   ├── skeleton.py      # Cleaning, normalization and features
│   ├── datasets.py      # PyTorch datasets and augmentation
│   └── synthetic.py     # Artificial signs for the sanity check
├── ablation/
│   ├── components.py    # The 8 conditions and the shuffled control
│   ├── keypoints.py     # Ablations on keypoints
│   └── video.py         # The same ablations on pixels
├── models/
│   ├── pose_transformer.py
│   └── factory.py       # Both models and their optimizer
├── training/
│   ├── trainer.py
│   └── early_stopping.py
└── analysis/
    ├── metrics.py       # Accuracy, macro F1, Shapley values
    ├── runs.py          # Stored predictions
    └── report.py        # Tables and figures
scripts/server.sh        # All the steps on a GPU server
tests/                   # Fast tests, without downloads
docs/guia/               # Technical guide and report (in Spanish)
docs/synthetic/          # Results of the sanity check
results/                 # Tables with the metrics and the Shapley values
```

## References

- F. Ronchetti et al. *LSA64: An Argentinian Sign Language Dataset*. 2016.
- D. Tran et al. *A Closer Look at Spatiotemporal Convolutions for Action Recognition* (R(2+1)D). CVPR 2018.
- A. Dosovitskiy et al. *An Image is Worth 16x16 Words*. ICLR 2021.
- S. Hooker et al. *A Benchmark for Interpretability Methods in Deep Neural Networks* (ROAR). NeurIPS 2019.
- S. Lundberg and S. Lee. *A Unified Approach to Interpreting Model Predictions* (SHAP). NeurIPS 2017.

`src/training/early_stopping.py` comes from the course projects.
