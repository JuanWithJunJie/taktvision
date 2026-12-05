"""Wrist-relative scale-normalized hand kinematics + temporal velocity features.

Feature layout (252-dim per frame):
  - Static relative pose (126-dim): 2 hands * 21 landmarks * 3 coords (x, y, z)
    translated relative to each hand's wrist (landmark 0) and scaled by palm span
    ||landmark[9] - landmark[0]|| so features generalize across camera positions.
  - Temporal velocity (126-dim): frame-to-frame difference pose[t] - pose[t-1]
    for active hands, capturing motion direction and speed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

NUM_HANDS = 2
LANDMARKS_PER_HAND = 21
COORDS_PER_LANDMARK = 3
HAND_DIM = LANDMARKS_PER_HAND * COORDS_PER_LANDMARK  # 63
POSE_DIM = NUM_HANDS * HAND_DIM  # 126
FEATURE_DIM = POSE_DIM * 2  # 252
PALM_REF_INDEX = 9  # Middle-finger MCP joint
MIN_PALM_SCALE = 1e-4


def _normalize_single_hand(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Translate landmarks to wrist origin and normalize by palm length."""
    arr = np.zeros((LANDMARKS_PER_HAND, COORDS_PER_LANDMARK), dtype=np.float32)
    count = min(len(landmarks), LANDMARKS_PER_HAND)
    if count == 0:
        return arr.reshape(-1)

    for idx in range(count):
        pt = landmarks[idx]
        arr[idx, 0] = float(pt[0]) if len(pt) > 0 else 0.0
        arr[idx, 1] = float(pt[1]) if len(pt) > 1 else 0.0
        arr[idx, 2] = float(pt[2]) if len(pt) > 2 else 0.0

    wrist = arr[0].copy()
    rel = arr - wrist
    scale = float(np.linalg.norm(rel[PALM_REF_INDEX]))
    if scale < MIN_PALM_SCALE:
        # Fallback to max joint norm if middle MCP is degenerate
        scale = max(float(np.max(np.linalg.norm(rel, axis=1))), MIN_PALM_SCALE)
    rel /= scale
    return rel.reshape(-1)


def encode_hand_pose(hands: Sequence[dict[str, object]]) -> tuple[np.ndarray, list[bool]]:
    """Encode up to 2 hands into a 126-dim normalized pose vector + presence mask."""
    pose = np.zeros(POSE_DIM, dtype=np.float32)
    present = [False, False]

    # Sort hands deterministically left-to-right by wrist X coordinate
    sorted_hands = sorted(
        hands[:NUM_HANDS],
        key=lambda h: float(h["landmarks"][0][0]) if h.get("landmarks") else 1.0,
    )
    for slot, hand in enumerate(sorted_hands[:NUM_HANDS]):
        lms = hand.get("landmarks")
        if lms:
            start = slot * HAND_DIM
            pose[start : start + HAND_DIM] = _normalize_single_hand(lms)  # type: ignore[arg-type]
            present[slot] = True
    return pose, present


class HandKinematicsEncoder:
    """Stateful per-frame encoder producing 252-dim pose + velocity vectors."""

    def __init__(self) -> None:
        self._prev_pose: np.ndarray | None = None
        self._prev_present: list[bool] = [False, False]

    def reset(self) -> None:
        self._prev_pose = None
        self._prev_present = [False, False]

    def encode(self, hands: Sequence[dict[str, object]]) -> np.ndarray:
        pose, present = encode_hand_pose(hands)
        velocity = np.zeros(POSE_DIM, dtype=np.float32)

        if self._prev_pose is not None:
            for slot in range(NUM_HANDS):
                if present[slot] and self._prev_present[slot]:
                    s = slot * HAND_DIM
                    e = s + HAND_DIM
                    velocity[s:e] = pose[s:e] - self._prev_pose[s:e]

        self._prev_pose = pose
        self._prev_present = present
        return np.concatenate([pose, velocity], axis=0)


def resample_sequence(sequence: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly index-resample a (T, D) feature sequence to (target_len, D)."""
    n = len(sequence)
    if n == target_len:
        return sequence.astype(np.float32, copy=False)
    if n == 0:
        raise ValueError("Cannot resample an empty feature sequence.")
    positions = np.linspace(0, n - 1, target_len)
    indices = np.clip(np.round(positions).astype(int), 0, n - 1)
    return sequence[indices].astype(np.float32, copy=False)
