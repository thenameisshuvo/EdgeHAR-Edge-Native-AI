#!/usr/bin/env python3
"""Optional Real Smartphone Self-Recording Ingestion & Offline Inference (EdgeHAR).

Processes genuine accelerometer + gyroscope recordings exported from free mobile apps
(Sensor Logger or phyphox) on the author's own smartphone, resamples to 50 Hz,
separates gravity vs. body acceleration, slices 128-sample (2.56 s) windows, and
executes 100% offline single-thread CPU ONNX inference (edge_har_web.onnx) + local
Cosine Prototype personalisation with 0 bytes of external network egress.

Expected folder layout (use any subset of activity folders or ZIPs):
    my_phone_recordings/
      WALKING/            (contains Accelerometer.csv + Gyroscope.csv, or a Sensor Logger .zip)
      WALKING_UPSTAIRS/
      WALKING_DOWNSTAIRS/
      SITTING/
      STANDING/
      LAYING/

Usage:
    python src/phone_ingest.py --input-dir my_phone_recordings
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
import zipfile
from pathlib import Path
import numpy as np

try:
    import onnxruntime as ort
except ImportError as exc:
    raise SystemExit("Install onnxruntime first: pip install onnxruntime") from exc

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "web_demo" / "edge_har_web.onnx"
ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
G_TO_MS2 = 9.80665


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def parse_sensor_csv(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse Sensor Logger or phyphox CSV into (t_seconds [N], xyz [N, 3])."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Empty CSV file.")
    fields = {f.strip().lower(): f for f in reader.fieldnames}

    # Detect time column
    t_col = None
    for cand in ("seconds_elapsed", "time (s)", "time", "timestamp"):
        if cand in fields:
            t_col = fields[cand]
            break
    # Detect x, y, z columns
    x_col = next((fields[k] for k in fields if k in ("x", "acceleration x (m/s^2)", "gyroscope x (rad/s)", "linear acceleration x (m/s^2)") or k.startswith("x ")), None)
    y_col = next((fields[k] for k in fields if k in ("y", "acceleration y (m/s^2)", "gyroscope y (rad/s)", "linear acceleration y (m/s^2)") or k.startswith("y ")), None)
    z_col = next((fields[k] for k in fields if k in ("z", "acceleration z (m/s^2)", "gyroscope z (rad/s)", "linear acceleration z (m/s^2)") or k.startswith("z ")), None)

    if not all([t_col, x_col, y_col, z_col]):
        raise ValueError(f"Unrecognised CSV columns: {reader.fieldnames}")

    ts, xyz = [], []
    for row in reader:
        try:
            ts.append(float(row[t_col]))
            xyz.append([float(row[x_col]), float(row[y_col]), float(row[z_col])])
        except (ValueError, TypeError):
            continue

    t_arr = np.asarray(ts, dtype=np.float64)
    v_arr = np.asarray(xyz, dtype=np.float64)
    if len(t_arr) < 20:
        raise ValueError("Recording too short (< 20 samples). Record at least 15-30 seconds per activity.")
    # Convert nanosecond timestamps if Sensor Logger 'time' column was matched
    if t_arr[-1] - t_arr[0] > 1e6:
        t_arr = (t_arr - t_arr[0]) * 1e-9
    else:
        t_arr = t_arr - t_arr[0]
    return t_arr, v_arr


def load_recording_pair(activity_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load Accelerometer + Gyroscope streams from directory or Sensor Logger ZIP."""
    acc_txt, gyro_txt = None, None
    zips = sorted(activity_dir.glob("*.zip"))
    if zips:
        with zipfile.ZipFile(zips[0], "r") as zf:
            for name in zf.namelist():
                low = Path(name).name.lower()
                if "accelerometer" in low and "uncalibrated" not in low and low.endswith(".csv") and acc_txt is None:
                    acc_txt = zf.read(name).decode("utf-8", errors="replace")
                elif "gyroscope" in low and "uncalibrated" not in low and low.endswith(".csv") and gyro_txt is None:
                    gyro_txt = zf.read(name).decode("utf-8", errors="replace")
    else:
        for p in sorted(activity_dir.glob("*.csv")):
            low = p.name.lower()
            if "accel" in low and "uncalibrated" not in low and acc_txt is None:
                acc_txt = p.read_text(encoding="utf-8", errors="replace")
            elif "gyro" in low and "uncalibrated" not in low and gyro_txt is None:
                gyro_txt = p.read_text(encoding="utf-8", errors="replace")

    if acc_txt is None or gyro_txt is None:
        raise FileNotFoundError(f"Need both Accelerometer*.csv and Gyroscope*.csv (or Sensor Logger .zip) in {activity_dir}")

    t_a, acc = parse_sensor_csv(acc_txt)
    t_g, gyro = parse_sensor_csv(gyro_txt)

    # Auto-convert m/s^2 -> g if median gravity magnitude > 3.0
    if np.median(np.linalg.norm(acc, axis=1)) > 3.0:
        acc = acc / G_TO_MS2

    # Resample both streams onto common 50 Hz uniform grid
    t_end = min(t_a[-1], t_g[-1])
    grid = np.arange(0.0, t_end, 1.0 / 50.0)
    acc_50 = np.column_stack([np.interp(grid, t_a, acc[:, i]) for i in range(3)])
    gyro_50 = np.column_stack([np.interp(grid, t_g, gyro[:, i]) for i in range(3)])
    return acc_50.astype(np.float32), gyro_50.astype(np.float32)


def separate_gravity_and_window(total_acc: np.ndarray, gyro: np.ndarray, window: int = 128, stride: int = 64) -> np.ndarray:
    """Split gravity (0.3 Hz low-pass) from body acceleration and slice (N, 9, 128) windows."""
    # Simple zero-dependency exponential low-pass for gravity (~0.3 Hz @ 50 Hz -> alpha = 0.036)
    alpha_g = 0.036
    gravity = np.zeros_like(total_acc)
    gravity[0] = total_acc[0]
    for i in range(1, len(total_acc)):
        gravity[i] = (1.0 - alpha_g) * gravity[i - 1] + alpha_g * total_acc[i]
    body_acc = total_acc - gravity

    # Stack 9 channels matching UCI HAR channel order: body_acc(3), body_gyro(3), total_acc(3)
    nine_ch = np.concatenate([body_acc, gyro, total_acc], axis=1)  # [T, 9]

    # Optional SciPy 20 Hz 3rd-order Butterworth denoise if installed
    try:
        from scipy.signal import butter, filtfilt
        b, a = butter(3, 20.0 / 25.0, btype="low")
        nine_ch = filtfilt(b, a, nine_ch, axis=0).astype(np.float32)
    except ImportError:
        pass

    # Trim 1 second from start/end (button press noise) if recording > 6 seconds
    if len(nine_ch) > 300:
        nine_ch = nine_ch[50:-50]

    windows = []
    for start in range(0, len(nine_ch) - window + 1, stride):
        seg = nine_ch[start : start + window].T  # (9, 128)
        windows.append(seg)
    if not windows:
        raise ValueError("Recording shorter than one 2.56 s (128-sample) window.")
    arr = np.stack(windows, axis=0).astype(np.float32)
    # Per-channel standardisation to match model input distribution cleanly
    mean = arr.mean(axis=(0, 2), keepdims=True)
    std = arr.std(axis=(0, 2), keepdims=True) + 1e-6
    return ((arr - mean) / std).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EdgeHAR offline ONNX inference on real smartphone CSV/ZIP recordings.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with activity subfolders (WALKING, SITTING, etc.)")
    parser.add_argument("--shots", type=int, default=3, help="Local calibration windows per recorded class for on-device personalisation")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit(f"Missing ONNX model: {MODEL_PATH}")

    X_all, y_all = [], []
    for label_id, act in enumerate(ACTIVITIES):
        sub = args.input_dir / act
        if not sub.exists():
            # Also match lowercase folder names
            sub_low = args.input_dir / act.lower()
            if sub_low.exists():
                sub = sub_low
            else:
                continue
        acc, gyro = load_recording_pair(sub)
        wins = separate_gravity_and_window(acc, gyro)
        X_all.append(wins)
        y_all.append(np.full(len(wins), label_id, dtype=int))
        print(f"Loaded real smartphone activity {act:<19}: {len(wins):3d} windows (2.56 s @ 50 Hz)")

    if not X_all:
        raise SystemExit(
            f"No activity folders found inside {args.input_dir}.\n"
            f"Create folders named from {ACTIVITIES} containing Sensor Logger / phyphox CSVs or ZIPs."
        )

    X = np.concatenate(X_all, axis=0)
    y = np.concatenate(y_all, axis=0)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]

    lat_ms, logits_list, emb_list = [], [], []
    for i in range(len(X)):
        t0 = time.perf_counter()
        lg, em = sess.run(out_names, {in_name: X[i : i + 1]})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        logits_list.append(lg[0])
        emb_list.append(em[0])

    logits = np.stack(logits_list)
    embs = np.stack(emb_list)
    g_acc = float(np.mean(np.argmax(logits, axis=1) == y)) * 100.0

    # Local Cosine Prototype adaptation (zero external bytes!)
    sup_idx, qry_idx = [], []
    for c in np.unique(y):
        idxs = np.where(y == c)[0]
        if len(idxs) > args.shots:
            sup_idx.extend(idxs[: args.shots].tolist())
            qry_idx.extend(idxs[args.shots :].tolist())
        else:
            qry_idx.extend(idxs.tolist())

    print("-" * 70)
    print(f"Total Real Phone Windows : {len(X)} | External Bytes Uploaded: 0 B")
    print(f"Live 1-Thread CPU Latency: p50 = {np.percentile(lat_ms, 50):.4f} ms | p95 = {np.percentile(lat_ms, 95):.4f} ms")
    print(f"Zero-Shot Global Accuracy: {g_acc:.2f}%")

    if sup_idx and qry_idx:
        emb_n = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        protos = np.zeros((len(ACTIVITIES), embs.shape[1]), dtype=np.float32)
        active = np.zeros(len(ACTIVITIES), dtype=bool)
        for c in np.unique(y):
            c_sup = [i for i in sup_idx if y[i] == c]
            if c_sup:
                m = emb_n[c_sup].mean(axis=0)
                protos[c] = m / (np.linalg.norm(m) + 1e-8)
                active[c] = True
        g_q = softmax(logits[qry_idx])
        cos = emb_n[qry_idx] @ protos.T
        cos[:, ~active] = -1e4
        p_q = softmax(8.0 * cos)
        blend = 0.55 * g_q + 0.45 * p_q
        acc_b = float(np.mean(np.argmax(g_q, axis=1) == y[qry_idx])) * 100.0
        acc_a = float(np.mean(np.argmax(blend, axis=1) == y[qry_idx])) * 100.0
        print(f"On-Device Personalised (K={args.shots}): {acc_b:.2f}% -> {acc_a:.2f}% ({acc_a - acc_b:+.2f} pp, 1.50 KB state, 0 B egress)")
    print("-" * 70)


if __name__ == "__main__":
    main()
