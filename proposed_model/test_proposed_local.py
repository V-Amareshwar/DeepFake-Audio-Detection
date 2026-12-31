"""
Local CPU Sanity, Speed, and Gradient Verification for CodecFlowNet.
Runs without requiring the full Kaggle datasets.
"""

import torch

from proposed_model.augmentations import CodecChannelAugment, apply_stress_condition
from proposed_model.metrics import benchmark_latency, compute_all_metrics, model_disk_size_kb
from proposed_model.model import BaselineFlowFakeWrapper, CodecFlowNet
from proposed_model.train_kaggle import compute_joint_loss, mix_partial_spoof_batch


def main():
    print("1. Instantiating CodecFlowNet v1, CodecFlowNet v2 (2D Dual-Rate), and BaselineFlowFakeWrapper...")
    proposed_v1 = CodecFlowNet(
        sample_rate=16000,
        n_fft=512,
        hop_length=160,
        n_bands=64,
        hidden_size=48,
        feature_mode="dual_delta",
        temporal_mode="cfc",
        use_2d_frontend=False,
    )
    proposed = CodecFlowNet(
        sample_rate=16000,
        n_fft=512,
        hop_length=160,
        n_bands=64,
        hidden_size=64,
        feature_mode="dual_delta_all",
        temporal_mode="cfc",
        use_2d_frontend=True,
    )
    baseline = BaselineFlowFakeWrapper(checkpoint_path="MLAAD_Trained_Model.pth")

    p1_params = proposed_v1.count_parameters()
    p_params = proposed.count_parameters()
    b_params = sum(p.numel() for p in baseline.parameters())
    p_kb = model_disk_size_kb(proposed)
    b_kb = model_disk_size_kb(baseline)
    print(f"   Proposed v1 Params: {p1_params:,}")
    print(f"   Proposed v2 Params: {p_params:,} ({p_kb:.1f} KB)")
    print(f"   Baseline Params   : {b_params:,} ({b_kb:.1f} KB)")

    print("2. Verifying forward pass, v1 compat, segment localization, and backward gradients...")
    wav = torch.randn(4, 16000 * 4)  # 4-second clips at 16 kHz
    lbl = torch.tensor([1.0, 0.0, 1.0, 0.0])
    out_v1 = proposed_v1.forward_with_details(wav)
    assert out_v1["clip_logit"].shape == (4,)

    aug = CodecChannelAugment()
    aug.train()
    wav_aug = aug(wav)
    assert wav_aug.shape == wav.shape

    wav_mix, lbl_mix, cut_ratios = mix_partial_spoof_batch(wav_aug, lbl, prob=0.5)
    out = proposed.forward_with_details(wav_mix)
    assert out["clip_logit"].shape == (4,)
    assert out["segment_logits"].dim() == 2 and out["segment_logits"].size(0) == 4
    print(f"   Output clip_logit shape: {out['clip_logit'].shape}, segment_logits shape: {out['segment_logits'].shape}")

    loss = compute_joint_loss(out, lbl_mix, cut_ratios, pos_weight=torch.tensor([1.0]))
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in proposed.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    print(f"   Joint training loss={loss.item():.4f}, non-null finite gradients verified across {len(grad_norms)} tensors.")

    print("3. Verifying stress-test transforms & metrics calculation...")
    for cond in ["clean", "aac_6khz", "mp3_4_5khz", "phone_narrow", "noise_15db", "noise_5db"]:
        out_c = apply_stress_condition(wav[0], cond, sample_rate=16000)
        assert out_c.shape == wav[0].shape and torch.isfinite(out_c).all()
    m = compute_all_metrics([1, 0, 1, 0, 1, 0], [0.92, 0.11, 0.85, 0.24, 0.77, 0.08])
    print(f"   Sample metrics check: ACC={m['acc']:.2f}, EER={m['eer']:.2f}, ECE={m['ece']:.4f}")

    print("4. Benchmarking CPU latency (1 x 4.0s clip)...")
    lat_prop = benchmark_latency(proposed, input_shape=(1, 64000), device="cpu", warmup=3, runs=10)
    lat_base = benchmark_latency(baseline, input_shape=(1, 64000), device="cpu", warmup=3, runs=10)
    speedup = lat_base["mean_ms"] / max(lat_prop["mean_ms"], 1e-6)
    print(f"   Baseline FlowFake CPU latency : {lat_base['mean_ms']:.1f} ms")
    print(f"   Proposed CodecFlowNet CPU lat : {lat_prop['mean_ms']:.1f} ms ({speedup:.2f}x faster on CPU!)")

    print("\nALL LOCAL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
