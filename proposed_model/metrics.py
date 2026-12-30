"""
Publication-Grade Evaluation Metrics:
- Accuracy, Precision, Recall, F1, AUC-ROC, EER (%)
- Expected Calibration Error (ECE)
- Parameter Count, Disk Size (KB), CPU/GPU Inference Latency (ms)
"""

import os
import tempfile
import time
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from scipy.interpolate import interp1d
from scipy.optimize import brentq


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Equal Error Rate (EER) in [0, 1]."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    try:
        return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))
    except Exception:
        fnr = 1.0 - tpr
        idx = int(np.argmin(np.abs(fpr - fnr)))
        return float((fpr[idx] + fnr[idx]) / 2.0)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Expected Calibration Error (ECE).
    Measures whether predicted confidence matches true empirical accuracy.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    preds = (y_prob >= 0.5).astype(np.float64)
    confs = np.where(preds == 1, y_prob, 1.0 - y_prob)
    accs = (preds == y_true).astype(np.float64)

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(accs[mask]) - np.mean(confs[mask]))
    return float(ece)


def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Return dictionary of all standard audio anti-spoofing + calibration metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if len(y_true) == 0:
        return {"n": 0, "acc": 0.0, "prec": 0.0, "rec": 0.0, "f1": 0.0, "auc": 0.0, "eer": 0.0, "ece": 0.0}

    y_pred = (y_prob >= threshold).astype(np.int64)
    has_both = len(np.unique(y_true)) >= 2
    return {
        "n": int(len(y_true)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "prec": float(precision_score(y_true, y_pred, zero_division=0)),
        "rec": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_prob)) if has_both else 0.0,
        "eer": compute_eer(y_true, y_prob) if has_both else 0.0,
        "ece": compute_ece(y_true, y_prob),
    }


def model_disk_size_kb(model: torch.nn.Module) -> float:
    """Measure serialized state_dict size in KB."""
    with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as tmp:
        path = tmp.name
    try:
        torch.save(model.state_dict(), path)
        return os.path.getsize(path) / 1024.0
    finally:
        if os.path.exists(path):
            os.remove(path)


@torch.no_grad()
def benchmark_latency(
    model: torch.nn.Module,
    input_shape=(1, 64000),
    device: str = "cpu",
    warmup: int = 5,
    runs: int = 20,
) -> dict:
    """Measure mean and std inference latency (ms) on target device."""
    dev = torch.device(device)
    model = model.to(dev).eval()
    x = torch.randn(*input_shape, device=dev)

    for _ in range(warmup):
        _ = model(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "device": device,
        "batch_size": input_shape[0],
        "duration_s": input_shape[1] / 16000.0,
        "mean_ms": float(np.mean(times_ms)),
        "std_ms": float(np.std(times_ms)),
    }
