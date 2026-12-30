"""
CodecFlowNet: Proposed Extension to FlowFake for Publication.

Modules:
- features: Dual-stream acoustic features (LFCC/Linear + Log-Mel + Temporal Deltas)
- augmentations: Pure-PyTorch codec, telephone channel, and noise augmentations
- model: Multi-Scale SE-ResCNN (InstanceNorm) + Bidirectional CfC + Attention/Localization Head
- datasets: Unified loaders for ASVspoof 2019 LA, FoR, ITW, MLAAD + Partial-Spoof & Codec Stress Tests
- metrics: EER, ACC, AUC, F1, ECE calibration, parameter count, and latency benchmarking
"""

from .features import DualAcousticFrontend
from .augmentations import CodecChannelAugment, apply_stress_condition
from .model import CodecFlowNet, BaselineFlowFakeWrapper
from .metrics import compute_all_metrics, compute_ece, benchmark_latency

__all__ = [
    "DualAcousticFrontend",
    "CodecChannelAugment",
    "apply_stress_condition",
    "CodecFlowNet",
    "BaselineFlowFakeWrapper",
    "compute_all_metrics",
    "compute_ece",
    "benchmark_latency",
]
