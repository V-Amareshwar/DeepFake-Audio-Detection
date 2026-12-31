"""
Pure-PyTorch On-the-Fly Codec, Channel, and Noise Augmentations.

Designed to simulate real-world recording degradations during training AND
benchmark stress-testing without needing external FFmpeg/subprocess overhead:
- Social media / MP3 / AAC lossy high-frequency roll-off
- Telephone / Mobile voice memo narrowband bandpass (300 - 3400 Hz)
- Additive background noise at controlled SNR (dB)
- Quantization / bitrate distortion & gain variation
"""

import math
import random
import torch
import torch.nn as nn


def apply_fft_bandlimit(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    low_hz: float = 0.0,
    high_hz: float = 8000.0,
) -> torch.Tensor:
    """Apply smooth frequency bandlimiting via rFFT (works on 1D [L] or 2D [B, L])."""
    squeeze = False
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
        squeeze = True

    length = waveform.size(-1)
    freqs = torch.fft.rfftfreq(length, d=1.0 / sample_rate, device=waveform.device)
    spec = torch.fft.rfft(waveform, dim=-1)

    mask = torch.ones_like(freqs)
    if low_hz > 0.0:
        # Smooth transition below low_hz
        low_taper = torch.clamp((freqs - (low_hz * 0.7)) / max(low_hz * 0.3, 1.0), 0.0, 1.0)
        mask = mask * low_taper
    if high_hz < sample_rate / 2.0:
        # Smooth roll-off above high_hz (models MP3/AAC/Opus cutoff)
        roll_width = max(high_hz * 0.15, 200.0)
        high_taper = torch.clamp((high_hz + roll_width - freqs) / roll_width, 0.0, 1.0)
        mask = mask * high_taper

    filtered = torch.fft.irfft(spec * mask.unsqueeze(0), n=length, dim=-1)
    return filtered.squeeze(0) if squeeze else filtered


def add_snr_noise(waveform: torch.Tensor, snr_db: float) -> torch.Tensor:
    """Add Gaussian white/pink-like background noise at exact target SNR (dB)."""
    noise = torch.randn_like(waveform)
    sig_power = waveform.pow(2).mean(dim=-1, keepdim=True) + 1e-10
    noise_power = noise.pow(2).mean(dim=-1, keepdim=True) + 1e-10
    scale = torch.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
    return waveform + scale * noise


def apply_quantization_distortion(waveform: torch.Tensor, levels: int = 256) -> torch.Tensor:
    """Simulate low-bitrate / mu-law-like coarse quantization noise."""
    peak = waveform.abs().amax(dim=-1, keepdim=True) + 1e-8
    normed = waveform / peak
    quantized = torch.round(normed * (levels / 2.0)) / (levels / 2.0)
    return quantized * peak


def apply_stress_condition(
    waveform: torch.Tensor,
    condition: str,
    sample_rate: int = 16000,
) -> torch.Tensor:
    """
    Deterministic evaluation stress-test transform for benchmarking.

    Conditions:
    - "clean":        Unmodified waveform
    - "aac_6khz":     Simulates YouTube/AAC/MP3 lowpass cutoff (~6.0 kHz) + mild quantization
    - "mp3_4_5khz":   Simulates low-bitrate MP3/Opus compression (~4.5 kHz cutoff)
    - "phone_narrow": Simulates mobile phone/telephone channel (300 - 3400 Hz + quantization)
    - "noise_15db":   Background noise at 15 dB SNR
    - "noise_5db":    Heavy background noise at 5 dB SNR
    """
    if condition == "clean":
        return waveform
    if condition == "aac_6khz":
        out = apply_fft_bandlimit(waveform, sample_rate, low_hz=0.0, high_hz=6000.0)
        return apply_quantization_distortion(out, levels=512)
    if condition == "mp3_4_5khz":
        out = apply_fft_bandlimit(waveform, sample_rate, low_hz=40.0, high_hz=4500.0)
        return apply_quantization_distortion(out, levels=256)
    if condition == "phone_narrow":
        out = apply_fft_bandlimit(waveform, sample_rate, low_hz=300.0, high_hz=3400.0)
        return apply_quantization_distortion(out, levels=256)
    if condition == "noise_15db":
        return add_snr_noise(waveform, snr_db=15.0)
    if condition == "noise_5db":
        return add_snr_noise(waveform, snr_db=5.0)
    raise ValueError(f"Unknown stress condition: {condition}")


class CodecChannelAugment(nn.Module):
    """
    Random training-time augmentation pipeline to enforce codec and channel invariance.
    Applied to waveforms [B, L] or [L] during training only.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        p_bandlimit: float = 0.40,
        p_noise: float = 0.35,
        p_quant: float = 0.25,
        p_gain: float = 0.50,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.p_bandlimit = p_bandlimit
        self.p_noise = p_noise
        self.p_quant = p_quant
        self.p_gain = p_gain

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return waveform

        x = waveform.clone()
        single = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            single = True

        # 1. Random gain variation (teaches volume invariance)
        if random.random() < self.p_gain:
            gains = torch.empty(x.size(0), 1, device=x.device).uniform_(0.3, 1.5)
            x = x * gains

        # 2. Random codec / phone bandwidth simulation
        if random.random() < self.p_bandlimit:
            mode = random.choice(["aac", "mp3", "phone"])
            if mode == "aac":
                x = apply_fft_bandlimit(x, self.sample_rate, low_hz=0.0, high_hz=random.uniform(5500.0, 7200.0))
            elif mode == "mp3":
                x = apply_fft_bandlimit(x, self.sample_rate, low_hz=30.0, high_hz=random.uniform(4000.0, 5500.0))
            else:
                x = apply_fft_bandlimit(x, self.sample_rate, low_hz=random.uniform(200.0, 350.0), high_hz=random.uniform(3200.0, 3800.0))

        # 3. Random background noise
        if random.random() < self.p_noise:
            snr = random.uniform(10.0, 28.0)
            x = add_snr_noise(x, snr_db=snr)

        # 4. Random bitrate quantization
        if random.random() < self.p_quant:
            x = apply_quantization_distortion(x, levels=random.choice([128, 256, 512]))

        return x.squeeze(0) if single else x
