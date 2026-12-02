"""UCI HAR wearable sensor data loader with local noise reduction and strict subject-disjoint splits.

Dataset: Human Activity Recognition Using Smartphones (Anguita et al., 2013), UCI ML Repository #240.
9 inertial signal channels (body_acc_x/y/z, body_gyro_x/y/z, total_acc_x/y/z) x 128 timesteps (50 Hz).
6 classes: 0=WALKING, 1=WALKING_UPSTAIRS, 2=WALKING_DOWNSTAIRS, 3=SITTING, 4=STANDING, 5=LAYING.
"""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

UCI_HAR_URLS = [
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
]

SIGNAL_FILES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]

ACTIVITY_LABELS = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


@dataclass
class SubjectDisjointDataset:
    X_train: np.ndarray        # (N_train, 9, 128) float32
    y_train: np.ndarray        # (N_train,) int64
    subj_train: np.ndarray     # (N_train,) int64
    X_val: np.ndarray          # (N_val, 9, 128) float32
    y_val: np.ndarray          # (N_val,) int64
    subj_val: np.ndarray       # (N_val,) int64
    X_test: np.ndarray         # (N_test, 9, 128) float32
    y_test: np.ndarray         # (N_test,) int64
    subj_test: np.ndarray      # (N_test,) int64
    channel_mean: np.ndarray   # (1, 9, 1) float32 fitted ONLY on X_train
    channel_std: np.ndarray    # (1, 9, 1) float32 fitted ONLY on X_train
    dataset_sha256: str


def download_uci_har(data_dir: Path) -> tuple[Path, str]:
    """Download and extract official UCI HAR Dataset if absent; returns (extracted_root, zip_sha256)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    outer_zip = data_dir / "uci_har.zip"

    if not outer_zip.exists():
        last_err: Exception | None = None
        for url in UCI_HAR_URLS:
            try:
                print(f"[data_loader] Downloading UCI HAR from {url} ...")
                urllib.request.urlretrieve(url, outer_zip)
                break
            except Exception as exc:
                last_err = exc
        if not outer_zip.exists():
            raise RuntimeError(f"Failed to download UCI HAR dataset: {last_err}")

    sha256 = hashlib.sha256(outer_zip.read_bytes()).hexdigest()

    extracted = data_dir / "UCI HAR Dataset"
    if not (extracted / "train" / "Inertial Signals").exists():
        with zipfile.ZipFile(outer_zip, "r") as zf:
            zf.extractall(data_dir)
        # Official UCI repo #240 wraps 'UCI HAR Dataset.zip' inside the outer archive
        inner_zip = data_dir / "UCI HAR Dataset.zip"
        if inner_zip.exists() and not (extracted / "train" / "Inertial Signals").exists():
            with zipfile.ZipFile(inner_zip, "r") as zf_inner:
                zf_inner.extractall(data_dir)

    if not (extracted / "train" / "Inertial Signals").exists():
        raise FileNotFoundError(f"UCI HAR Inertial Signals not found under {extracted}")
    return extracted, sha256


def local_butterworth_denoise(
    X: np.ndarray,
    fs: float = 50.0,
    cutoff_hz: float = 20.0,
    order: int = 3,
) -> np.ndarray:
    """On-device zero-phase Butterworth low-pass filter to attenuate high-frequency sensor jitter."""
    nyq = 0.5 * fs
    normal_cutoff = min(0.95, cutoff_hz / nyq)
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    filtered = filtfilt(b, a, X, axis=-1)
    return filtered.astype(np.float32)


def _load_split(root: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sig_dir = root / split / "Inertial Signals"
    channels = []
    for sig in SIGNAL_FILES:
        fpath = sig_dir / f"{sig}_{split}.txt"
        arr = np.loadtxt(fpath, dtype=np.float32)  # (N, 128)
        channels.append(arr)
    X = np.stack(channels, axis=1)  # (N, 9, 128)
    y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64) - 1  # 0-indexed [0..5]
    subj = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subj


def load_uci_har_subject_disjoint(
    data_dir: Path,
    val_subject_count: int = 4,
    seed: int = 42,
    apply_denoise: bool = True,
) -> SubjectDisjointDataset:
    """Load UCI HAR with strict subject-disjoint train/val/test partitions and train-only normalisation."""
    root, sha256 = download_uci_har(data_dir)
    X_tr_all, y_tr_all, s_tr_all = _load_split(root, "train")
    X_test, y_test, s_test = _load_split(root, "test")

    if apply_denoise:
        X_tr_all = local_butterworth_denoise(X_tr_all)
        X_test = local_butterworth_denoise(X_test)

    # Strictly partition training subjects into train vs validation subjects (zero subject leakage)
    rng = np.random.default_rng(seed)
    unique_tr_subjects = np.sort(np.unique(s_tr_all))
    val_subjects = set(rng.choice(unique_tr_subjects, size=val_subject_count, replace=False).tolist())
    val_mask = np.isin(s_tr_all, list(val_subjects))
    tr_mask = ~val_mask

    X_train, y_train, s_train = X_tr_all[tr_mask], y_tr_all[tr_mask], s_tr_all[tr_mask]
    X_val, y_val, s_val = X_tr_all[val_mask], y_tr_all[val_mask], s_tr_all[val_mask]

    # Assert strict subject disjointness across all three splits
    assert set(np.unique(s_train)).isdisjoint(set(np.unique(s_val))), "Train/Val subject leakage!"
    assert set(np.unique(s_train)).isdisjoint(set(np.unique(s_test))), "Train/Test subject leakage!"
    assert set(np.unique(s_val)).isdisjoint(set(np.unique(s_test))), "Val/Test subject leakage!"

    # Fit channel-wise standardisation statistics strictly on X_train
    ch_mean = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    ch_std = (X_train.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)

    X_train = ((X_train - ch_mean) / ch_std).astype(np.float32)
    X_val = ((X_val - ch_mean) / ch_std).astype(np.float32)
    X_test = ((X_test - ch_mean) / ch_std).astype(np.float32)

    return SubjectDisjointDataset(
        X_train=X_train,
        y_train=y_train,
        subj_train=s_train,
        X_val=X_val,
        y_val=y_val,
        subj_val=s_val,
        X_test=X_test,
        y_test=y_test,
        subj_test=s_test,
        channel_mean=ch_mean,
        channel_std=ch_std,
        dataset_sha256=sha256,
    )
