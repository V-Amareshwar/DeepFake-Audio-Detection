"""
CodecFlowNet: Proposed Codec-Robust Continuous-Time Audio Deepfake Detector.

Key architectural differences over FlowFake (arXiv:2606.19579v1):
1. DualAcousticFrontend: High-res Linear-Filterbank (LFCC) + Log-Mel + Delta trajectories.
2. MultiScaleSEEncoder: Parallel dilated depthwise-separable 1D convs (d=1,2,4) + SE channel
   attention + InstanceNorm1d (volume-invariant) + 4x temporal downsampling so full 10s clips
   are covered without truncation.
3. BiCfCLayer: Bidirectional Closed-form Continuous-time (CfC) Liquid cell with adaptive
   time gating, eliminating FlowFake's slow RK4 ODE inner loop while retaining continuous-time
   multi-timescale dynamics. (Also supports temporal_mode="rk4_ltc" for ablation.)
4. AttentiveStatsAndSegmentHead: Attentive mean+std pooling across ALL frames plus a
   per-frame segment localization head to catch partial/ending deepfakes.

Label Convention (matches project & frontend/app.py):
    1 = Real (bonafide)
    0 = Fake (spoof)
    Output logit > 0 => higher probability of Real.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import DualAcousticFrontend


class SqueezeExcite1D(nn.Module):
    """Lightweight channel attention focusing on artifact-bearing frequency/feature bands."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        s = x.mean(dim=-1)
        s = F.silu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1)
        return x * s


class MultiScaleSEResBlock(nn.Module):
    """
    Parallel multi-dilation depthwise convolutions (d=1, 2, 4) + pointwise fusion + SE + InstanceNorm.
    Captures local vocoder glitches and broader formant transitions in parallel without BatchNorm
    energy-collapse issues.
    """

    def __init__(self, channels: int, stride: int = 2, use_multiscale: bool = True, use_instancenorm: bool = True):
        super().__init__()
        self.use_multiscale = use_multiscale
        norm_cls = (lambda c: nn.InstanceNorm1d(c, affine=True)) if use_instancenorm else nn.BatchNorm1d

        if use_multiscale:
            self.dw1 = nn.Conv1d(channels, channels, kernel_size=3, stride=stride, padding=1, dilation=1, groups=channels)
            self.dw2 = nn.Conv1d(channels, channels, kernel_size=3, stride=stride, padding=2, dilation=2, groups=channels)
            self.dw4 = nn.Conv1d(channels, channels, kernel_size=3, stride=stride, padding=4, dilation=4, groups=channels)
            self.pw = nn.Conv1d(channels * 3, channels, kernel_size=1)
        else:
            self.dw1 = nn.Conv1d(channels, channels, kernel_size=3, stride=stride, padding=1, groups=channels)
            self.pw = nn.Conv1d(channels, channels, kernel_size=1)

        self.norm = norm_cls(channels)
        self.se = SqueezeExcite1D(channels)
        self.skip = nn.AvgPool1d(kernel_size=stride, stride=stride) if stride > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_multiscale:
            out = torch.cat([self.dw1(x), self.dw2(x), self.dw4(x)], dim=1)
        else:
            out = self.dw1(x)
        out = self.pw(out)
        out = F.silu(self.norm(out))
        out = self.se(out)
        res = self.skip(x)
        # Align length if odd input length produced +/-1 frame difference
        min_t = min(out.size(-1), res.size(-1))
        return out[..., :min_t] + res[..., :min_t]


class SpectroTemporal2DStem(nn.Module):
    """
    2D Spectro-Temporal convolutional front-end over stacked (LogMel, LogLin, DeltaMel, DeltaLin)
    streams [B, S, n_bands, T]. Preserves adjacent-frequency harmonic grids (4-8 kHz vocoder
    artifacts) before pooling into 4 frequency sub-bands (0-2, 2-4, 4-6, 6-8 kHz).
    """

    def __init__(self, n_streams: int, n_bands: int, hidden_size: int = 64, use_instancenorm: bool = True):
        super().__init__()
        self.n_streams = n_streams
        self.n_bands = n_bands
        norm2d = (lambda c: nn.InstanceNorm2d(c, affine=True)) if use_instancenorm else nn.BatchNorm2d
        norm1d = (lambda c: nn.InstanceNorm1d(c, affine=True)) if use_instancenorm else nn.BatchNorm1d

        self.conv2d_1 = nn.Conv2d(n_streams, 24, kernel_size=3, stride=1, padding=1)
        self.bn2d_1 = norm2d(24)
        self.conv2d_2 = nn.Conv2d(24, 32, kernel_size=3, stride=(2, 1), padding=1)
        self.bn2d_2 = norm2d(32)
        self.proj = nn.Conv1d(32 * 4, hidden_size, kernel_size=1)
        self.proj_norm = norm1d(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        h2 = x.view(B, self.n_streams, self.n_bands, T)
        h2 = F.silu(self.bn2d_1(self.conv2d_1(h2)))
        h2 = F.silu(self.bn2d_2(self.conv2d_2(h2)))  # [B, 32, F//2, T]
        f_bins = h2.size(2)
        pool_k = max(1, f_bins // 4)
        pooled = F.avg_pool2d(h2, kernel_size=(pool_k, 1), stride=(pool_k, 1))[:, :, :4, :]  # [B, 32, 4, T]
        flat = pooled.reshape(B, 32 * 4, T)
        return F.silu(self.proj_norm(self.proj(flat)))


class MultiScaleSEEncoder(nn.Module):
    """Projects acoustic features [B, C_in, T] -> compact [B, H, T//4] embeddings."""

    def __init__(
        self,
        in_channels: int,
        hidden_size: int = 48,
        use_multiscale: bool = True,
        use_instancenorm: bool = True,
        use_2d_frontend: bool = False,
        n_bands: int = 64,
    ):
        super().__init__()
        norm_cls = (lambda c: nn.InstanceNorm1d(c, affine=True)) if use_instancenorm else nn.BatchNorm1d
        if use_2d_frontend:
            n_streams = max(1, in_channels // max(1, n_bands))
            self.stem = SpectroTemporal2DStem(
                n_streams=n_streams,
                n_bands=n_bands,
                hidden_size=hidden_size,
                use_instancenorm=use_instancenorm,
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, hidden_size, kernel_size=3, stride=1, padding=1),
                norm_cls(hidden_size),
                nn.SiLU(),
            )
        self.block1 = MultiScaleSEResBlock(hidden_size, stride=2, use_multiscale=use_multiscale, use_instancenorm=use_instancenorm)
        self.block2 = MultiScaleSEResBlock(hidden_size, stride=2, use_multiscale=use_multiscale, use_instancenorm=use_instancenorm)

    def forward_multirate(self, x: torch.Tensor):
        x = self.stem(x)
        fast = self.block1(x)
        slow = self.block2(fast)
        return fast, slow

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, slow = self.forward_multirate(x)
        return slow


class CfCCell(nn.Module):
    """
    Closed-form Continuous-time (CfC) Liquid cell (Hasani et al., Nature Machine Intelligence 2022).
    Replaces iterative RK4 numerical integration with an exact closed-form liquid time-gating equation,
    making inference orders of magnitude faster on CPU while preserving adaptive time constants.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        cat_dim = input_size + hidden_size
        self.backbone = nn.Linear(cat_dim, hidden_size)
        self.ff1 = nn.Linear(hidden_size, hidden_size)
        self.ff2 = nn.Linear(hidden_size, hidden_size)
        self.time_a = nn.Linear(hidden_size, hidden_size)
        self.time_b = nn.Linear(hidden_size, hidden_size)

    def forward(self, x_t: torch.Tensor, h: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        z = F.silu(self.backbone(torch.cat([x_t, h], dim=-1)))
        f1 = torch.tanh(self.ff1(z))
        f2 = torch.tanh(self.ff2(z))
        t_gate = torch.sigmoid(-self.time_a(z) * dt + self.time_b(z))
        return f1 * (1.0 - t_gate) + t_gate * f2


class BiCfCLayer(nn.Module):
    """Bidirectional CfC layer processing every frame across the full temporal sequence."""

    def __init__(self, hidden_size: int = 48):
        super().__init__()
        self.hidden_size = hidden_size
        self.fwd_cell = CfCCell(hidden_size, hidden_size)
        self.bwd_cell = CfCCell(hidden_size, hidden_size)
        self.proj = nn.Linear(hidden_size * 2, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seq: [B, T, H]
        Returns:
            out: [B, T, H]
        """
        B, T, H = seq.shape
        h_f = seq.new_zeros(B, H)
        h_b = seq.new_zeros(B, H)

        fwd_states = []
        for t in range(T):
            h_f = self.fwd_cell(seq[:, t, :], h_f)
            fwd_states.append(h_f)

        bwd_states = [None] * T
        for t in range(T - 1, -1, -1):
            h_b = self.bwd_cell(seq[:, t, :], h_b)
            bwd_states[t] = h_b

        fwd = torch.stack(fwd_states, dim=1)
        bwd = torch.stack(bwd_states, dim=1)
        out = self.proj(torch.cat([fwd, bwd], dim=-1))
        return self.norm(out + seq)


class RK4LTCLayer(nn.Module):
    """Optional RK4-LTC temporal baseline inside the ablation suite (mirrors FlowFake ODE)."""

    def __init__(self, hidden_size: int = 48, tau_init: float = 0.1, dt: float = 0.01, unfolds: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.dt = dt
        self.unfolds = unfolds
        self.W_in = nn.Linear(hidden_size, hidden_size)
        self.W_rec = nn.Linear(hidden_size, hidden_size)
        self.vleak = nn.Parameter(torch.zeros(hidden_size))
        self.gleak = nn.Parameter(torch.ones(hidden_size))
        self.cm = nn.Parameter(torch.ones(hidden_size))
        self.log_tau = nn.Parameter(torch.full((hidden_size,), math.log(tau_init)))

    def _ode(self, h: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        gleak = self.gleak.clamp(min=0.1, max=10.0)
        cm = self.cm.clamp(min=0.1, max=10.0)
        total = self.W_in(x_t) + torch.tanh(self.W_rec(h)) + gleak * (self.vleak - h)
        return torch.clamp(total / cm, min=-5.0, max=5.0)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        B, T, H = seq.shape
        h = seq.new_zeros(B, H)
        states = []
        for t in range(T):
            x_t = seq[:, t, :]
            for _ in range(self.unfolds):
                k1 = self._ode(h, x_t)
                k2 = self._ode(h + 0.5 * self.dt * k1, x_t)
                k3 = self._ode(h + 0.5 * self.dt * k2, x_t)
                k4 = self._ode(h + self.dt * k3, x_t)
                h = h + self.dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            states.append(h)
        return torch.stack(states, dim=1)


class AttentiveStatsAndLocalizationHead(nn.Module):
    """
    Replaces FlowFake's final-step-only classifier.
    Outputs:
    - clip_logit: Attentive mean + std pooling across ALL temporal states
    - segment_logits: Per-frame Real/Fake logits [B, T'] enabling partial/ending fake detection
    """

    def __init__(self, hidden_size: int = 48, use_attention: bool = True, dropout: float = 0.15):
        super().__init__()
        self.use_attention = use_attention
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, max(hidden_size // 2, 16)),
            nn.Tanh(),
            nn.Linear(max(hidden_size // 2, 16), 1),
        )
        self.segment_head = nn.Linear(hidden_size, 1)
        feat_dim = hidden_size * 2 if use_attention else hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 32),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, seq: torch.Tensor):
        # seq: [B, T', H]
        segment_logits = self.segment_head(seq).squeeze(-1)  # [B, T']

        if self.use_attention:
            weights = torch.softmax(self.attn(seq), dim=1)  # [B, T', 1]
            mean = torch.sum(weights * seq, dim=1)          # [B, H]
            var = torch.sum(weights * (seq - mean.unsqueeze(1)).pow(2), dim=1)
            std = torch.sqrt(var.clamp(min=1e-6))
            pooled = torch.cat([mean, std], dim=-1)         # [B, 2H]
        else:
            weights = seq.new_full((seq.size(0), seq.size(1), 1), 1.0 / seq.size(1))
            pooled = seq[:, -1, :]                          # Final step only (baseline ablation)

        clip_logit = self.classifier(pooled).squeeze(-1)    # [B]
        return {
            "clip_logit": clip_logit,
            "segment_logits": segment_logits,
            "attn_weights": weights.squeeze(-1),
        }


class CodecFlowNet(nn.Module):
    """
    Proposed Codec-Robust Continuous-Time Deepfake Audio Detector.

    Accepts raw 16 kHz mono waveforms [B, L] directly so feature extraction,
    normalization, multi-scale encoding, CfC temporal flow, and segment localization
    form a single unified end-to-end model.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        n_bands: int = 64,
        hidden_size: int = 48,
        feature_mode: str = "dual_delta",
        temporal_mode: str = "cfc",
        use_multiscale: bool = True,
        use_instancenorm: bool = True,
        use_attention: bool = True,
        use_2d_frontend: bool = False,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.use_2d_frontend = use_2d_frontend
        self.frontend = DualAcousticFrontend(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_bands=n_bands,
            feature_mode=feature_mode,
        )
        self.encoder = MultiScaleSEEncoder(
            in_channels=self.frontend.out_channels,
            hidden_size=hidden_size,
            use_multiscale=use_multiscale,
            use_instancenorm=use_instancenorm,
            use_2d_frontend=use_2d_frontend,
            n_bands=n_bands,
        )
        if temporal_mode == "cfc":
            self.temporal = BiCfCLayer(hidden_size=hidden_size)
        elif temporal_mode == "rk4_ltc":
            self.temporal = RK4LTCLayer(hidden_size=hidden_size)
        else:
            raise ValueError(f"Unsupported temporal_mode: {temporal_mode}")

        if use_2d_frontend:
            self.dual_rate_proj = nn.Linear(hidden_size, hidden_size)
            self.dual_rate_norm = nn.LayerNorm(hidden_size)

        self.head = AttentiveStatsAndLocalizationHead(
            hidden_size=hidden_size,
            use_attention=use_attention,
            dropout=dropout,
        )

    def forward_with_details(self, waveform: torch.Tensor) -> dict:
        feats = self.frontend(waveform)           # [B, C, T]
        if self.use_2d_frontend:
            fast, slow = self.encoder.forward_multirate(feats)
            slow_dyn = self.temporal(slow.transpose(1, 2))
            fast_pooled = F.avg_pool1d(fast, kernel_size=2, stride=2)
            t_out = min(slow_dyn.size(1), fast_pooled.size(-1))
            fast_seq = fast_pooled[:, :, :t_out].transpose(1, 2)
            dyn = self.dual_rate_norm(slow_dyn[:, :t_out, :] + F.silu(self.dual_rate_proj(fast_seq)))
        else:
            emb = self.encoder(feats)             # [B, H, T']
            seq = emb.transpose(1, 2)             # [B, T', H]
            dyn = self.temporal(seq)              # [B, T', H]
        return self.head(dyn)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Returns clip-level logit [B] (compatible with standard PyTorch training loops)."""
        return self.forward_with_details(waveform)["clip_logit"]

    def predict_real_prob(self, waveform: torch.Tensor, partial_alpha: float = 0.25) -> torch.Tensor:
        """
        Compute calibrated Real probability blending clip-level logit with active-segment
        worst-frame Real probability (ignores silent tail bins).
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        out = self.forward_with_details(waveform)
        clip_p = torch.sigmoid(out["clip_logit"])
        seg_p = torch.sigmoid(out["segment_logits"])
        n_bins = seg_p.size(1)
        usable = (waveform.size(1) // n_bins) * n_bins
        if usable > 0:
            seg_rms = waveform[:, :usable].view(waveform.size(0), n_bins, -1).pow(2).mean(dim=2).sqrt()
            active_mask = seg_rms >= (seg_rms.amax(dim=1, keepdim=True) * 0.05 + 1e-8)
            masked_seg = torch.where(active_mask, seg_p, torch.ones_like(seg_p))
            has_active = active_mask.any(dim=1)
            min_seg_p = torch.where(has_active, masked_seg.min(dim=1).values, seg_p.min(dim=1).values)
        else:
            min_seg_p = seg_p.min(dim=1).values
        return (1.0 - partial_alpha) * clip_p + partial_alpha * min_seg_p

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class BaselineFlowFakeWrapper(nn.Module):
    """
    Exact wrapper around FlowFake's architecture (Mel + 5-layer Conv1D-BN + RK4-LTC)
    accepting raw 16 kHz waveforms [B, L] for fair speed/accuracy benchmarking.
    """

    def __init__(self, checkpoint_path: str = None, time_steps: int = 200, n_fft: int = 512, hop_length: int = 80, use_tanh_synapse: bool = False):
        super().__init__()
        import torchaudio
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=n_fft, hop_length=hop_length, n_mels=128
        )
        self.time_steps = time_steps
        self.hidden_size = 32
        self.dt = 0.01
        self.ode_unfolds = 2
        self.use_tanh_synapse = use_tanh_synapse

        self.conv_extractor = nn.Module()
        self.conv_extractor.conv1 = nn.Conv1d(128, 32, kernel_size=5, stride=1, padding=2)
        self.conv_extractor.bn1 = nn.BatchNorm1d(32)
        self.conv_extractor.conv2 = nn.Conv1d(32, 32, kernel_size=1, stride=1)
        self.conv_extractor.bn2 = nn.BatchNorm1d(32)
        self.conv_extractor.conv3 = nn.Conv1d(32, 32, kernel_size=3, stride=1, padding=1)
        self.conv_extractor.bn3 = nn.BatchNorm1d(32)
        self.conv_extractor.conv4 = nn.Conv1d(32, 32, kernel_size=3, stride=1, padding=1)
        self.conv_extractor.bn4 = nn.BatchNorm1d(32)
        self.conv_extractor.conv5 = nn.Conv1d(32, 32, kernel_size=1, stride=1)
        self.conv_extractor.bn5 = nn.BatchNorm1d(32)

        self.ltc_cell = nn.Module()
        self.ltc_cell.W_in = nn.Linear(32, 32)
        self.ltc_cell.W_rec = nn.Linear(32, 32)
        self.ltc_cell.log_tau = nn.Parameter(torch.full((32,), math.log(0.1)))
        self.ltc_cell.vleak = nn.Parameter(torch.zeros(32))
        self.ltc_cell.gleak = nn.Parameter(torch.ones(32))
        self.ltc_cell.cm = nn.Parameter(torch.ones(32))
        self.ltc_cell.mu = nn.Parameter(torch.randn(32, 32) * 0.1)
        self.ltc_cell.sigma = nn.Parameter(torch.ones(32, 32) * 2.0)
        self.ltc_cell.erev = nn.Parameter(torch.randn(32, 32) * 0.1)
        self.final_fc = nn.Linear(32, 1)

        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            incomp = self.load_state_dict(state, strict=False)
            bad_missing = [k for k in incomp.missing_keys if not k.startswith("mel_transform.")]
            if bad_missing or incomp.unexpected_keys:
                raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing}, unexpected={incomp.unexpected_keys}")

    def _ode(self, h: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        gleak = self.ltc_cell.gleak.clamp(min=0.1, max=10.0)
        cm = self.ltc_cell.cm.clamp(min=0.1, max=10.0)
        inp = self.ltc_cell.W_in(x_t)
        if self.use_tanh_synapse:
            syn = torch.tanh(self.ltc_cell.W_rec(h))
        else:
            syn_act = torch.sigmoid((h.unsqueeze(1) - self.ltc_cell.mu) / self.ltc_cell.sigma)
            syn = torch.sum(syn_act * self.ltc_cell.erev, dim=1)
        leak = gleak * (self.ltc_cell.vleak - h)
        return torch.clamp((inp + syn + leak) / cm, min=-5.0, max=5.0)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform / (torch.norm(waveform, dim=-1, keepdim=True) + 1e-8)
        mel = torch.log(self.mel_transform(waveform) + 1e-6)

        x = F.relu(self.conv_extractor.bn1(self.conv_extractor.conv1(mel)))
        x = F.relu(self.conv_extractor.bn2(self.conv_extractor.conv2(x)))
        x = F.relu(self.conv_extractor.bn3(self.conv_extractor.conv3(x)))
        x = F.relu(self.conv_extractor.bn4(self.conv_extractor.conv4(x)))
        x = F.relu(self.conv_extractor.bn5(self.conv_extractor.conv5(x)))

        h = waveform.new_zeros(waveform.size(0), self.hidden_size)
        steps = min(self.time_steps, x.size(-1))
        for t in range(steps):
            x_t = x[:, :, t]
            for _ in range(self.ode_unfolds):
                k1 = self._ode(h, x_t)
                k2 = self._ode(h + 0.5 * self.dt * k1, x_t)
                k3 = self._ode(h + 0.5 * self.dt * k2, x_t)
                k4 = self._ode(h + self.dt * k3, x_t)
                h = h + self.dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        return self.final_fc(h).squeeze(-1)
