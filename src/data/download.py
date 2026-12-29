"""Script to download LSA64 directly to the machine that runs the project."""

import hashlib
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

# "Cut" version, from the Google Drive link of facundoq.github.io/datasets/lsa64
DATASET_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=18VuWBAxHaSBbO7wx57kQVre78FN7GYzQ&export=download&confirm=t"
)
DATASET_SIZE = 1_504_519_604
DATASET_SHA256 = "0bba209f3f32357233612a374d68da408c7a978e09584ddff834c0c3c96257e3"
CHUNK_SIZE = 1 << 20


def download_file(url: str, path: Path, size: int) -> None:
    """Downloads a file, continuing from where a previous attempt stopped.

    Args:
        url: Address of the file.
        path: Where to save it.
        size: Size of the complete file in bytes.

    Raises:
        ConnectionError: If the server does not send the file.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    done = path.stat().st_size if path.exists() else 0
    if done >= size:
        return
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
    with urllib.request.urlopen(request, timeout=60) as response:  # nosec B310
        # Google Drive answers with a web page when it refuses a download
        if response.headers.get_content_type() == "text/html":
            raise ConnectionError(
                "Google Drive did not send the file (its daily limit may have been "
                "reached). Try again later: the download will be resumed."
            )
        is_resumed = response.status == 206
        with (
            path.open("ab" if is_resumed else "wb") as file,
            tqdm(
                total=size,
                initial=done if is_resumed else 0,
                unit="B",
                unit_scale=True,
                desc="Downloading",
            ) as progress,
        ):
            while chunk := response.read(CHUNK_SIZE):
                file.write(chunk)
                progress.update(len(chunk))


def verify_file(path: Path, sha256: str) -> None:
    """Checks that a file is complete and correct, and deletes it otherwise.

    Args:
        path: Downloaded file.
        sha256: Expected SHA-256 digest.

    Raises:
        ValueError: If the digest is different.
    """

    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != sha256:
        path.unlink()
        raise ValueError(f"'{path}' was corrupt and was deleted. Download it again.")


def download_dataset(videos_dir: Path, n_videos: int) -> None:
    """Downloads and unzips the videos, unless they are already there.

    Args:
        videos_dir: Folder for the ".mp4" files.
        n_videos: Number of videos of the complete dataset.
    """

    if len(list(videos_dir.rglob("*.mp4"))) >= n_videos:
        print(f"The videos are already in '{videos_dir}'.")
        return
    archive = videos_dir.with_suffix(".zip")
    download_file(DATASET_URL, archive, DATASET_SIZE)
    verify_file(archive, DATASET_SHA256)
    with zipfile.ZipFile(archive) as content:
        content.extractall(videos_dir)
    archive.unlink()  # only the videos are needed from now on
