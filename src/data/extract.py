"""Script to turn the LSA64 videos into keypoints and small RGB clips."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from src.data.index import find_clips
from src.data.skeleton import N_HAND, N_JOINTS, POSE_LANDMARKS

LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/1/holistic_landmarker.task"
)


# Colors of the gloves of LSA64 (right: magenta, left: green) as ranges of OpenCV HSV
GLOVE_COLORS = (((155, 120, 50), (178, 255, 255)), ((40, 110, 70), (75, 255, 255)))
SKIN_COLOR = (215, 165, 140)


@dataclass(frozen=True)
class ExtractionJob:
    """Everything a worker needs to process one video."""

    video_path: Path
    output_dir: Path
    landmarker_path: Path
    n_frames: int
    clip_size: int
    crop_scale: float
    save_frames: bool


def create_landmarker(model_path: Path) -> Any:
    """Loads the MediaPipe model that detects body and hands together.

    Args:
        model_path: Path of the ".task" file.

    Returns:
        Landmarker for independent images.
    """

    vision = mp.tasks.vision
    options = vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            # Read here because MediaPipe fails on Windows paths with accents
            model_asset_buffer=model_path.read_bytes(),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.IMAGE,
    )
    return vision.HolisticLandmarker.create_from_options(options)


def sample_frames(video_path: Path, n_frames: int) -> np.ndarray:
    """Reads frames spaced uniformly along a video.

    Args:
        video_path: Path of the video.
        n_frames: Number of frames to return. Short videos repeat frames.

    Returns:
        RGB frames. Dimensions: [n_frames, H, W, 3].

    Raises:
        ValueError: If the video cannot be read.
    """

    capture = cv2.VideoCapture(str(video_path))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = np.linspace(0, max(total - 1, 0), n_frames).round().astype(int)
    frames: dict[int, np.ndarray] = {}
    for index in range(total):
        if not capture.grab():
            break
        if index in wanted:
            success, frame = capture.retrieve()
            if success:
                frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    capture.release()

    if not frames:
        raise ValueError(f"'{video_path}' has no readable frames.")
    # The frame count of some containers is approximate: use the closest one read
    available = np.array(list(frames))
    closest = [available[np.abs(available - index).argmin()] for index in wanted]
    return np.stack([frames[index] for index in closest])


def _to_pixels(landmarks: list[Any], width: int, height: int) -> np.ndarray:
    """Converts MediaPipe landmarks to pixels.

    Args:
        landmarks: Detected landmarks (empty if the detection failed).
        width: Width of the image.
        height: Height of the image.

    Returns:
        Coordinates. Dimensions: [len(landmarks), 2].
    """

    points = [(point.x * width, point.y * height) for point in landmarks]
    return np.array(points, dtype=np.float32).reshape(-1, 2)


def hide_gloves(frame: np.ndarray) -> np.ndarray:
    """Paints the gloves with a skin color, keeping their shading.

    MediaPipe misses many hands with colored gloves. The result is only used to detect
    the joints: the RGB clips keep the original colors.

    Args:
        frame: RGB frame. Dimensions: [H, W, 3].

    Returns:
        New frame.
    """

    output = frame.copy()
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    for low, high in GLOVE_COLORS:
        found = cv2.inRange(hsv, np.array(low), np.array(high))
        mask = cv2.dilate(found, np.ones((5, 5), np.uint8)) > 0
        if mask.any():
            light = frame[mask].max(axis=1).astype(np.float32)
            light /= max(float(np.percentile(light, 90)), 1.0)
            painted = light[:, None] * np.array(SKIN_COLOR)
            output[mask] = np.clip(painted, 0, 255).astype(np.uint8)
    return output


def detect_joints(landmarker: Any, frames: np.ndarray) -> np.ndarray:
    """Detects the joints of every frame.

    Args:
        landmarker: MediaPipe landmarker.
        frames: RGB frames. Dimensions: [T, H, W, 3].

    Returns:
        Pixel coordinates, NaN when missing. Dimensions: [T, N_JOINTS, 2].
    """

    height, width = frames.shape[1:3]
    joints = np.full((len(frames), N_JOINTS, 2), np.nan, dtype=np.float32)
    n_body = len(POSE_LANDMARKS)
    for index, frame in enumerate(frames):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=hide_gloves(frame))
        result = landmarker.detect(image)
        pose = _to_pixels(result.pose_landmarks, width, height)
        left = _to_pixels(result.left_hand_landmarks, width, height)
        right = _to_pixels(result.right_hand_landmarks, width, height)
        if len(pose):
            joints[index, :n_body] = pose[list(POSE_LANDMARKS)]
        if len(left):
            joints[index, n_body : n_body + N_HAND] = left
        if len(right):
            joints[index, n_body + N_HAND :] = right
    return joints


def crop_square(
    frames: np.ndarray, joints: np.ndarray, size: int, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Crops a square centered on the shoulders.

    A square as tall as the video cuts the hands of the widest signs, so it can be
    larger. The rows outside the video are black.

    Args:
        frames: RGB frames. Dimensions: [T, H, W, 3].
        joints: Pixel coordinates. Dimensions: [T, N_JOINTS, 2].
        size: Side of the output in pixels.
        scale: Side of the square divided by the height of the video.

    Returns:
        Frames [T, size, size, 3] and joints in fractions of the square.
    """

    height, width = frames.shape[1:3]
    side = min(round(height * scale), width)
    border = max(side - height, 0)
    top = border // 2
    shoulders = joints[:, 1:3, 0]
    center = width / 2 if np.isnan(shoulders).all() else float(np.nanmedian(shoulders))
    left = int(np.clip(center - side / 2, 0, width - side))
    resized = []
    for frame in frames:
        square = cv2.copyMakeBorder(
            frame[:, left : left + side], top, border - top, 0, 0, cv2.BORDER_CONSTANT
        )
        resized.append(cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA))
    return np.stack(resized), (joints - np.array([left, -top], np.float32)) / side


# Every worker process keeps its own landmarker, because loading it is slow
_LANDMARKERS: dict[Path, Any] = {}


def process_video(job: ExtractionJob) -> tuple[str, float]:
    """Extracts and saves the keypoints (and frames) of one video.

    Args:
        job: Paths and settings.

    Returns:
        Name of the clip and fraction of frames with at least one hand detected.
    """

    stem = job.video_path.stem
    if job.landmarker_path not in _LANDMARKERS:
        _LANDMARKERS[job.landmarker_path] = create_landmarker(job.landmarker_path)

    frames = sample_frames(job.video_path, job.n_frames)
    joints = detect_joints(_LANDMARKERS[job.landmarker_path], frames)
    clip, joints = crop_square(frames, joints, job.clip_size, job.crop_scale)

    if job.save_frames:
        np.save(job.output_dir / f"{stem}_frames.npy", clip)
    # Saved last: its existence marks the clip as finished
    np.savez(job.output_dir / f"{stem}.npz", joints=joints)

    n_body = len(POSE_LANDMARKS)
    hands = ~np.isnan(joints[:, [n_body, n_body + N_HAND], 0])
    return stem, float(hands.any(axis=1).mean())


def _is_pending(job: ExtractionJob) -> bool:
    """Tells whether a video still has to be processed.

    Args:
        job: Job of the video.

    Returns:
        True if any of its outputs is missing.
    """

    keypoints = job.output_dir / f"{job.video_path.stem}.npz"
    frames = job.output_dir / f"{job.video_path.stem}_frames.npy"
    return not keypoints.exists() or (job.save_frames and not frames.exists())


def extract_dataset(
    videos_dir: Path, template: ExtractionJob, n_workers: int
) -> dict[str, float]:
    """Processes all the videos in parallel, skipping the finished ones.

    Args:
        videos_dir: Folder with the ".mp4" files.
        template: Job with the common settings (its video path is ignored).
        n_workers: Number of processes.

    Returns:
        Hand detection rate of each processed clip.
    """

    find_clips(videos_dir, ".mp4")  # checks the names before starting
    template.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        replace(template, video_path=path) for path in sorted(videos_dir.rglob("*.mp4"))
    ]
    pending = [job for job in jobs if _is_pending(job)]
    with ProcessPoolExecutor(n_workers) as pool:
        results = pool.map(process_video, pending, chunksize=4)
        return dict(tqdm(results, total=len(pending), desc="Extracting"))
