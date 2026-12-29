"""Tests of the extraction, with a fake landmarker instead of MediaPipe."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from src.data import extract
from src.data.skeleton import LEFT_HAND, N_JOINTS, RIGHT_HAND


class FakeLandmarker:
    """Detects a centered body and only the right hand."""

    def detect(self, _: Any) -> SimpleNamespace:
        """Returns constant landmarks."""

        point = SimpleNamespace(x=0.5, y=0.25)
        return SimpleNamespace(
            pose_landmarks=[point] * 33,
            left_hand_landmarks=[],
            right_hand_landmarks=[point] * 21,
        )


@pytest.fixture
def video_path(tmp_path: Path) -> Path:
    """Writes a video of 20 frames that get brighter."""

    path = tmp_path / "001_002_003.mp4"
    codec = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), codec, 30, (160, 90))
    for index in range(20):
        writer.write(np.full((90, 160, 3), index * 12, dtype=np.uint8))
    writer.release()
    return path


def test_sample_frames_covers_the_video(video_path: Path) -> None:
    """Checks the dimensions and that first and last frames are included."""

    frames = extract.sample_frames(video_path, 5)
    assert frames.shape == (5, 90, 160, 3)
    brightness = frames.mean(axis=(1, 2, 3))
    assert (np.diff(brightness) > 0).all()
    assert brightness[0] < 10
    assert brightness[-1] > 215


def test_sample_frames_repeats_in_short_videos(video_path: Path) -> None:
    """Checks a video with fewer frames than requested."""

    assert len(extract.sample_frames(video_path, 32)) == 32


def test_unreadable_video(tmp_path: Path) -> None:
    """Checks the error with a corrupt file."""

    path = tmp_path / "001_001_001.mp4"
    path.write_bytes(b"nothing")
    with pytest.raises(ValueError):
        extract.sample_frames(path, 4)


@pytest.mark.parametrize("scale", [1.0, 1.3])
def test_crop_follows_the_signer(scale: float) -> None:
    """Checks that joints and pixels stay aligned after cropping."""

    frames = np.zeros((2, 90, 160, 3), dtype=np.uint8)
    frames[:, 40:50, 115:125] = 255
    joints = np.full((2, N_JOINTS, 2), np.nan, dtype=np.float32)
    joints[:, 1:3] = (120, 45)
    clip, scaled = extract.crop_square(frames, joints, 90, scale)
    assert clip.shape == (2, 90, 90, 3)
    column, row = (scaled[0, 1] * 90).astype(int)
    assert clip[0, row, column].min() == 255


def test_gloves_are_painted_like_skin() -> None:
    """Checks that only the gloves change color."""

    frame = np.full((40, 90, 3), 120, dtype=np.uint8)
    frame[10:30, 10:30] = (190, 20, 100)  # magenta
    frame[10:30, 60:80] = (60, 220, 60)  # green
    painted = extract.hide_gloves(frame)
    np.testing.assert_allclose(painted[20, 20], extract.SKIN_COLOR, atol=2)
    np.testing.assert_allclose(painted[20, 70], extract.SKIN_COLOR, atol=2)
    np.testing.assert_array_equal(painted[:, 40:50], frame[:, 40:50])


def test_process_video(
    video_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks the saved files and that finished clips are skipped."""

    monkeypatch.setattr(extract, "_LANDMARKERS", {Path("model"): FakeLandmarker()})
    job = extract.ExtractionJob(video_path, tmp_path, Path("model"), 4, 48, 1.0, True)
    assert extract._is_pending(job)  # pylint: disable=protected-access
    stem, rate = extract.process_video(job)
    assert (stem, rate) == ("001_002_003", 1.0)
    assert not extract._is_pending(job)  # pylint: disable=protected-access

    assert np.load(tmp_path / f"{stem}_frames.npy").shape == (4, 48, 48, 3)
    with np.load(tmp_path / f"{stem}.npz") as file:
        joints = np.asarray(file["joints"])
    assert np.isnan(joints[:, LEFT_HAND]).all()
    np.testing.assert_allclose(joints[:, RIGHT_HAND][..., 0], 0.5, atol=0.01)
    np.testing.assert_allclose(joints[:, RIGHT_HAND][..., 1], 0.25, atol=0.01)
