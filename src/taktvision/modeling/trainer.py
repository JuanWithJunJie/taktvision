"""Training, pseudo-labeling, hard-negative ingestion, and ONNX export pipeline."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np

from taktvision.config import AppConfig
from taktvision.perception.features import FEATURE_DIM, HandKinematicsEncoder


def extract_features_from_videos(
    config: AppConfig,
    base_dir: Path,
    video_path: Path | None = None,
    video_dir: Path | None = None,
) -> list[Path]:
    """Extract 252-dim wrist-relative hand kinematics (.npy) from MP4/AVI/MOV videos."""
    import cv2  # type: ignore[import-not-found]

    from taktvision.perception.hand_tracker import HandTracker

    out_dir = config.resolve_path(config.paths.features_dir, base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if video_path is not None:
        videos = [video_path]
    else:
        src_dir = video_dir or config.resolve_path(config.paths.videos_dir, base_dir)
        videos = sorted(
            p for p in src_dir.glob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
        )

    tracker = HandTracker()
    encoder = HandKinematicsEncoder()
    saved: list[Path] = []
    try:
        for vpath in videos:
            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                continue
            encoder.reset()
            rows: list[np.ndarray] = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                _, hands = tracker.process(frame, draw=False)
                rows.append(encoder.encode(hands))
            cap.release()
            if rows:
                arr = np.stack(rows, axis=0).astype(np.float32)
                dst = out_dir / f"{vpath.stem}.npy"
                np.save(dst, arr)
                saved.append(dst)
    finally:
        tracker.close()
    return saved


def _read_timeline_rows(timeline_csv: Path) -> list[dict[str, str]]:
    if not timeline_csv.exists():
        return []
    with timeline_csv.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ingest_pending_samples(config: AppConfig, base_dir: Path, clean: bool = False) -> tuple[int, int]:
    """Merge captured hard-negative/timeout windows into training features + timeline CSV."""
    pending_dir = config.resolve_path(config.paths.pending_dir, base_dir)
    pending_csv = pending_dir / "pending_labels.csv"
    pending_feats = pending_dir / "features"
    dst_feats = config.resolve_path(config.paths.features_dir, base_dir)
    timeline_csv = config.resolve_path(config.paths.timeline_csv, base_dir)

    if not pending_csv.exists():
        return 0, 0

    dst_feats.mkdir(parents=True, exist_ok=True)
    timeline_csv.parent.mkdir(parents=True, exist_ok=True)

    label_to_step = {s.label: s for s in config.steps}
    copied = 0
    if pending_feats.exists():
        for npy in pending_feats.glob("*.npy"):
            dst = dst_feats / npy.name
            if not dst.exists():
                shutil.copy2(npy, dst)
                copied += 1

    existing_videos = {r.get("video_name", "") for r in _read_timeline_rows(timeline_csv)}
    write_header = not timeline_csv.exists() or timeline_csv.stat().st_size == 0

    added = 0
    duration_sec = round(config.model.target_window / max(config.video.stream_fps, 1.0), 3)
    with pending_csv.open(encoding="utf-8-sig") as src, timeline_csv.open(
        "a", newline="", encoding="utf-8"
    ) as dst:
        writer = csv.writer(dst)
        if write_header:
            writer.writerow(["video_name", "step_code", "label", "start_sec", "end_sec"])
        for row in csv.DictReader(src):
            fname = row.get("file", "")
            label = row.get("label", "")
            if not fname or not label or not (dst_feats / fname).exists():
                continue
            video_name = f"{Path(fname).stem}.mp4"
            if video_name in existing_videos:
                continue
            step = label_to_step.get(label)
            code = step.code if step else label
            writer.writerow([video_name, code, label, 0.0, duration_sec])
            existing_videos.add(video_name)
            added += 1

    if clean and pending_dir.exists():
        shutil.rmtree(pending_dir)

    return copied, added


def _augment_windows(
    x: np.ndarray,
    y: np.ndarray,
    copies: int = 2,
    noise_std: float = 0.015,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs = [x]
    ys = [y]
    seq_len = x.shape[1]
    for _ in range(copies):
        aug = x.copy()
        aug += rng.normal(0.0, noise_std, size=aug.shape).astype(np.float32)
        scales = rng.uniform(0.92, 1.08, size=(len(aug), 1, 1)).astype(np.float32)
        aug *= scales
        # Gentle per-sample temporal warp
        warped = np.empty_like(aug)
        for i in range(len(aug)):
            steps = rng.uniform(0.6, 1.4, size=seq_len)
            idx = np.clip(np.cumsum(steps) / steps.sum() * (seq_len - 1), 0, seq_len - 1).astype(int)
            warped[i] = aug[i, idx]
        xs.append(warped)
        ys.append(y.copy())
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def train_tcn_model(
    config: AppConfig,
    base_dir: Path,
    epochs: int = 60,
    lr: float = 1e-3,
    batch_size: int = 64,
    val_video: str | None = None,
) -> dict[str, object]:
    """Train ActionTCN on extracted 252-dim kinematics + timeline CSV annotations."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader, TensorDataset  # type: ignore[import-not-found]

    from taktvision.modeling.tcn import ActionTCN

    feats_dir = config.resolve_path(config.paths.features_dir, base_dir)
    timeline_csv = config.resolve_path(config.paths.timeline_csv, base_dir)
    weights_path = config.resolve_path(config.model.weights_path, base_dir)
    meta_path = config.resolve_path(config.model.metadata_path, base_dir)

    rows = _read_timeline_rows(timeline_csv)
    if not rows:
        raise FileNotFoundError(f"Timeline annotations missing or empty: {timeline_csv}")

    labels = ["background", *[s.label for s in config.steps]]
    label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    code_to_label = {s.code.upper(): s.label for s in config.steps}

    window = config.model.target_window
    fps_default = config.video.stream_fps

    train_x, train_y, val_x, val_y = [], [], [], []
    for npy_path in sorted(feats_dir.glob("*.npy")):
        arr = np.load(npy_path).astype(np.float32)
        if len(arr) < window:
            continue
        vname = f"{npy_path.stem}.mp4"
        frame_labels = np.zeros(len(arr), dtype=np.int64)
        for r in rows:
            if r.get("video_name") != vname:
                continue
            raw_lbl = (r.get("label") or "").strip()
            raw_code = (r.get("step_code") or r.get("step_id") or "").strip().upper()
            resolved = raw_lbl if raw_lbl in label_to_id else code_to_label.get(raw_code, "")
            if resolved not in label_to_id:
                continue
            sf = max(0, min(int(float(r["start_sec"]) * fps_default), len(arr) - 1))
            ef = max(0, min(int(float(r["end_sec"]) * fps_default), len(arr)))
            frame_labels[sf:ef] = label_to_id[resolved]

        xw = np.stack([arr[i : i + window] for i in range(0, len(arr) - window + 1)], axis=0)
        yw = np.array([frame_labels[i + window - 1] for i in range(0, len(arr) - window + 1)], dtype=np.int64)
        if val_video and vname == val_video:
            val_x.append(xw)
            val_y.append(yw)
        else:
            train_x.append(xw)
            train_y.append(yw)

    if not train_x:
        raise RuntimeError(f"No usable training feature files found in {feats_dir}")

    tx = np.concatenate(train_x, axis=0)
    ty = np.concatenate(train_y, axis=0)
    if val_x:
        vx = np.concatenate(val_x, axis=0)
        vy = np.concatenate(val_y, axis=0)
    else:
        perm = np.random.default_rng(42).permutation(len(tx))
        cut = max(1, len(perm) // 5)
        vx, vy = tx[perm[:cut]], ty[perm[:cut]]
        tx, ty = tx[perm[cut:]], ty[perm[cut:]]

    tx, ty = _augment_windows(tx, ty)

    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    model = ActionTCN(input_dim=tx.shape[2], hidden_channels=128, num_classes=len(labels)).to(device)
    counts = np.bincount(ty, minlength=len(labels)).astype(np.float32)
    weights = np.where(counts > 0, len(ty) / (len(labels) * counts), 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).float().to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_loader = DataLoader(TensorDataset(torch.from_numpy(tx), torch.from_numpy(ty)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(vx), torch.from_numpy(vy)), batch_size=batch_size)

    best_acc = 0.0
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(dim=1)
                correct += int((preds == yb).sum().item())
                total += len(yb)
        acc = correct / max(total, 1)
        if acc >= best_acc:
            best_acc = acc
            torch.save(model.state_dict(), weights_path)

    meta = {
        "architecture": "ActionTCN",
        "feature_dim": int(tx.shape[2]),
        "target_window": window,
        "hidden_channels": 128,
        "dilations": [1, 2, 4, 8],
        "labels": labels,
        "best_val_accuracy": round(best_acc, 4),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def export_model_onnx(config: AppConfig, base_dir: Path) -> Path:
    """Export trained PyTorch ActionTCN checkpoint to ONNX for lightweight edge inference."""
    import torch  # type: ignore[import-not-found]

    from taktvision.modeling.tcn import ActionTCN

    weights_path = config.resolve_path(config.model.weights_path, base_dir)
    meta_path = config.resolve_path(config.model.metadata_path, base_dir)
    onnx_path = config.resolve_path(config.model.onnx_path, base_dir)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = ActionTCN(
        input_dim=int(meta.get("feature_dim", FEATURE_DIM)),
        hidden_channels=int(meta.get("hidden_channels", 128)),
        num_classes=len(meta["labels"]),
        dilations=tuple(meta.get("dilations", [1, 2, 4, 8])),
    )
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()

    dummy = torch.zeros(1, int(meta.get("target_window", 48)), int(meta.get("feature_dim", FEATURE_DIM)))
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["kinematics"],
        output_names=["logits"],
        dynamic_axes={"kinematics": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    return onnx_path
