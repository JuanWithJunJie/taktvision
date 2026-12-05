"""Lazy MediaPipe Hands tracker wrapper for video/camera perception."""

from __future__ import annotations

from typing import Any


class HandTracker:
    """Extracts up to 2 hands (21 3D landmarks each) via MediaPipe Hands."""

    def __init__(
        self,
        max_num_hands: int = 2,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        try:
            import cv2  # type: ignore[import-not-found]
            import mediapipe as mp  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Vision dependencies are required for real video/camera tracking. "
                "Install them with: pip install -e '.[vision]'"
            ) from exc

        self._cv2 = cv2
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_bgr: Any, draw: bool = True) -> tuple[Any, list[dict[str, Any]]]:
        rgb = self._cv2.cvtColor(frame_bgr, self._cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)
        canvas = frame_bgr.copy() if draw else frame_bgr
        hands_out: list[dict[str, Any]] = []

        if result.multi_hand_landmarks:
            for idx, hand_lm in enumerate(result.multi_hand_landmarks):
                if draw:
                    self._mp_draw.draw_landmarks(
                        canvas,
                        hand_lm,
                        self._mp_hands.HAND_CONNECTIONS,
                        self._mp_draw.DrawingSpec(color=(64, 240, 180), thickness=3, circle_radius=4),
                        self._mp_draw.DrawingSpec(color=(0, 195, 255), thickness=2, circle_radius=3),
                    )
                lms = [[float(lm.x), float(lm.y), float(lm.z)] for lm in hand_lm.landmark]
                hands_out.append({"hand_index": idx, "landmarks": lms})

        return canvas, hands_out

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None
