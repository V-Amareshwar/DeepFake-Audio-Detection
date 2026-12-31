"""
Dual-Stream Acoustic Feature Extraction for Codec-Robust Deepfake Detection.

Addresses FlowFake's Mel-only limitation by preserving:
1. Linear-frequency high-resolution spectral cues (where neural vocoders leave artifacts)
2. Log-Mel perceptual cues (vocal tract formants)
3. First-order temporal derivatives (delta) capturing frame-to-frame trajectory velocity
"""

import torch
import torch.nn as nn
import torchaudio


def compute_delta(feat: torch.Tensor, win_length: int = 5) -> torch.Tensor:
    """Compute first-order temporal delta using torchaudio.functional.compute_deltas."""
    return torchaudio.functional.compute_deltas(feat, win_length=win_length)


class DualAcousticFrontend(nn.Module):
    """
    Converts 16 kHz mono waveforms [B, L] into multi-channel acoustic maps [B, C, T].

    Supported feature_mode options (for ablation studies):
    - "mel":            64 Log-Mel bands only (C = 64)
    - "lfcc":           64 Linear-Filterbank cepstral/log-energy bands only (C = 64)
    - "dual":           64 Log-Mel + 64 Log-Linear bands (C = 128)
    - "dual_delta":     64 Log-Mel + 64 Log-Linear + 64 Delta-Mel (C = 192)
    - "dual_delta_all": 64 Log-Mel + 64 Log-Linear + 64 Delta-Mel + 64 Delta-Lin (C = 256) [v2 Default]
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        n_bands: int = 64,
        feature_mode: str = "dual_delta",
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_bands = n_bands
        self.feature_mode = feature_mode

        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=n_fft,
            hop_length=hop_length,
            power=2.0,
        )

        # Mel filterbank buffer: [n_freqs, n_bands]
        n_freqs = n_fft // 2 + 1
        mel_fb = torchaudio.functional.melscale_fbanks(
            n_freqs=n_freqs,
            f_min=20.0,
            f_max=sample_rate / 2.0,
            n_mels=n_bands,
            sample_rate=sample_rate,
        )
        self.register_buffer("mel_fb", mel_fb)

        # Linear-spaced triangular filterbank buffer: preserves 4-8 kHz vocoder resolution
        lin_fb = torchaudio.functional.linear_fbanks(
            n_freqs=n_freqs,
            f_min=20.0,
            f_max=sample_rate / 2.0,
            n_filter=n_bands,
            sample_rate=sample_rate,
        )
        self.register_buffer("lin_fb", lin_fb)

    @property
    def out_channels(self) -> int:
        if self.feature_mode in ("mel", "lfcc"):
            return self.n_bands
        if self.feature_mode == "dual":
            return self.n_bands * 2
        if self.feature_mode == "dual_delta":
            return self.n_bands * 3
        if self.feature_mode == "dual_delta_all":
            return self.n_bands * 4
        raise ValueError(f"Unsupported feature_mode: {self.feature_mode}")

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: [B, L] or [L] float tensor at 16 kHz.
        Returns:
            features: [B, C, T] tensor.
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        # Per-clip L2 energy normalization prevents volume/duration scaling issues
        waveform = waveform / (torch.norm(waveform, dim=-1, keepdim=True) + 1e-8)

        # Power spectrogram: [B, n_freqs, T]
        spec = self.spectrogram(waveform)

        mel_fb = self.mel_fb.to(spec.dtype)
        lin_fb = self.lin_fb.to(spec.dtype)

        # [B, T, n_freqs] @ [n_freqs, n_bands] -> [B, n_bands, T]
        mel = torch.matmul(spec.transpose(-1, -2), mel_fb).transpose(-1, -2)
        log_mel = torch.log(mel + 1e-6)

        if self.feature_mode == "mel":
            return log_mel

        lin = torch.matmul(spec.transpose(-1, -2), lin_fb).transpose(-1, -2)
        log_lin = torch.log(lin + 1e-6)

        if self.feature_mode == "lfcc":
            return log_lin

        if self.feature_mode == "dual":
            return torch.cat([log_mel, log_lin], dim=1)

        if self.feature_mode == "dual_delta":
            delta_mel = compute_delta(log_mel, win_length=5)
            return torch.cat([log_mel, log_lin, delta_mel], dim=1)

        if self.feature_mode == "dual_delta_all":
            delta_mel = compute_delta(log_mel, win_length=5)
            delta_lin = compute_delta(log_lin, win_length=5)
            return torch.cat([log_mel, log_lin, delta_mel, delta_lin], dim=1)

        raise ValueError(f"Unsupported feature_mode: {self.feature_mode}")
