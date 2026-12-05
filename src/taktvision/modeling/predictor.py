"""Unified multi-scale temporal predictors (PyTorch TCN, ONNX Runtime, and Demo)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path

import numpy as np

from taktvision.config import AppConfig
from taktvision.perception.features import resample_sequence


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class TemporalPredictor(ABC):
    """Abstract multi-scale temporal action predictor with EMA smoothing."""

    backend_name: str = "abstract"

    def __init__(self, labels: list[str], window_sizes: list[int], target_window: int, ema_alpha: float = 0.45) -> None:
        self.labels = labels
        self.window_sizes = sorted(window_sizes)
        self.target_window = target_window
        self.ema_alpha = ema_alpha
        self.buffer: deque[np.ndarray] = deque(maxlen=max(self.window_sizes))
        self._ema: np.ndarray | None = None

    def reset(self) -> None:
        self.buffer.clear()
        self._ema = None

    def latest_window(self) -> np.ndarray | None:
        if len(self.buffer) < self.target_window:
            return None
        return np.stack(list(self.buffer)[-self.target_window :], axis=0).astype(np.float32)

    @abstractmethod
    def _infer_batch(self, batch: np.ndarray) -> np.ndarray:
        """Run model on (N, target_window, feature_dim) and return (N, num_classes) logits."""

    def predict(
        self,
        feature_vec: np.ndarray,
        hint_label: str | None = None,
        hint_confidence: float = 0.0,
    ) -> dict[str, float]:
        del hint_label, hint_confidence
        self.buffer.append(feature_vec)
        if len(self.buffer) < min(self.window_sizes):
            return {lbl: (1.0 if lbl == "background" else 0.0) for lbl in self.labels}

        arr = np.stack(self.buffer, axis=0)
        windows = [
            resample_sequence(arr[-w:], self.target_window)
            for w in self.window_sizes
            if len(arr) >= w
        ]
        batch = np.stack(windows, axis=0).astype(np.float32)
        logits = self._infer_batch(batch)
        probs = _softmax(logits).mean(axis=0)

        if self._ema is None:
            self._ema = probs
        else:
            self._ema = self.ema_alpha * probs + (1.0 - self.ema_alpha) * self._ema

        return {lbl: float(self._ema[i]) for i, lbl in enumerate(self.labels)}


class PyTorchTcnPredictor(TemporalPredictor):
    backend_name = "pytorch-tcn"

    def __init__(self, weights_path: Path, meta_path: Path, window_sizes: list[int], target_window: int) -> None:
        import torch  # type: ignore[import-not-found]

        from taktvision.modeling.tcn import ActionTCN

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = list(meta["labels"])
        super().__init__(labels=labels, window_sizes=window_sizes, target_window=target_window)

        self._torch = torch
        self._device = (
            "cuda:0"
            if torch.cuda.is_available()
            else "mps"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "cpu"
        )
        self._model = ActionTCN(
            input_dim=int(meta["feature_dim"]),
            hidden_channels=int(meta.get("hidden_channels", 128)),
            num_classes=len(labels),
            dilations=tuple(meta.get("dilations", [1, 2, 4, 8])),
        ).to(self._device)
        self._model.load_state_dict(torch.load(weights_path, map_location=self._device, weights_only=True))
        self._model.eval()

    def _infer_batch(self, batch: np.ndarray) -> np.ndarray:
        with self._torch.no_grad():
            tensor = self._torch.from_numpy(batch).to(self._device)
            logits = self._model(tensor)
            return logits.detach().cpu().numpy()


class OnnxTcnPredictor(TemporalPredictor):
    backend_name = "onnxruntime-tcn"

    def __init__(self, onnx_path: Path, meta_path: Path, window_sizes: list[int], target_window: int) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = list(meta["labels"])
        super().__init__(labels=labels, window_sizes=window_sizes, target_window=target_window)

        self._session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def _infer_batch(self, batch: np.ndarray) -> np.ndarray:
        outputs = self._session.run(None, {self._input_name: batch.astype(np.float32)})
        return np.asarray(outputs[0], dtype=np.float32)


class DemoSchedulePredictor(TemporalPredictor):
    """Lightweight deterministic predictor paired with DemoStreamSource."""

    backend_name = "demo-simulator"

    def __init__(self, step_labels: list[str], window_sizes: list[int], target_window: int) -> None:
        super().__init__(
            labels=["background", *step_labels],
            window_sizes=window_sizes,
            target_window=target_window,
            ema_alpha=0.55,
        )

    def _infer_batch(self, batch: np.ndarray) -> np.ndarray:
        return np.zeros((len(batch), len(self.labels)), dtype=np.float32)

    def predict(
        self,
        feature_vec: np.ndarray,
        hint_label: str | None = None,
        hint_confidence: float = 0.0,
    ) -> dict[str, float]:
        self.buffer.append(feature_vec)
        probs = {lbl: 0.02 for lbl in self.labels}
        if hint_label and hint_label in probs:
            conf = max(0.05, min(0.96, float(hint_confidence)))
            probs[hint_label] = conf
            rem = max(0.0, 1.0 - conf)
            others = [lbl for lbl in self.labels if lbl != hint_label]
            if others:
                probs["background"] = round(rem * 0.7, 4)
                rest = (rem * 0.3) / max(len(others) - 1, 1)
                for lbl in others:
                    if lbl != "background":
                        probs[lbl] = round(rest, 4)
        else:
            probs["background"] = 0.92
        return probs


def build_predictor(config: AppConfig, base_dir: Path, force_demo: bool = False) -> TemporalPredictor:
    """Resolve the best available predictor backend based on config & installed artifacts."""
    step_labels = [s.label for s in config.steps]
    backend = "demo" if force_demo else config.model.backend
    onnx_path = config.resolve_path(config.model.onnx_path, base_dir)
    pt_path = config.resolve_path(config.model.weights_path, base_dir)
    meta_path = config.resolve_path(config.model.metadata_path, base_dir)

    if backend == "demo":
        return DemoSchedulePredictor(step_labels, config.model.window_sizes, config.model.target_window)

    if backend in ("auto", "onnx") and onnx_path.exists() and meta_path.exists():
        try:
            return OnnxTcnPredictor(onnx_path, meta_path, config.model.window_sizes, config.model.target_window)
        except ImportError:
            if backend == "onnx":
                raise

    if backend in ("auto", "pytorch") and pt_path.exists() and meta_path.exists():
        try:
            return PyTorchTcnPredictor(pt_path, meta_path, config.model.window_sizes, config.model.target_window)
        except ImportError:
            if backend == "pytorch":
                raise

    if backend in ("onnx", "pytorch"):
        raise FileNotFoundError(
            f"Requested model backend '{backend}' but model files were not found "
            f"(checked {onnx_path}, {pt_path}, {meta_path}). Run `taktvision train` first."
        )

    return DemoSchedulePredictor(step_labels, config.model.window_sizes, config.model.target_window)
