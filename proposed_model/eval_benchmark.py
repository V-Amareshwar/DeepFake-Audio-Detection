"""
Publication Evaluation & Stress-Test Benchmark Script.

Generates CSV tables directly for your paper:
1. Cross-dataset evaluation (ASV19, FoR, ITW, MLAAD)
2. Codec & Channel stress-test (clean, AAC 6kHz, MP3 4.5kHz, phone narrowband, 15dB & 5dB noise)
3. Partial-Spoof / Ending-Tamper evaluation (Real start + Fake ending splices)
4. Model efficiency comparison (Params, Disk Size KB, CPU & GPU Latency ms) against FlowFake baseline
"""

import argparse
import csv
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from proposed_model.augmentations import apply_stress_condition
from proposed_model.datasets import (
    AudioDeepfakeDataset,
    PartialSpoofEvalDataset,
    auto_discover_kaggle_roots,
    auto_discover_modern_roots,
    get_dataset_entries,
)
from proposed_model.metrics import benchmark_latency, compute_all_metrics, model_disk_size_kb
from proposed_model.model import BaselineFlowFakeWrapper, CodecFlowNet


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    stress_condition: str = "clean",
    is_proposed: bool = True,
    partial_alpha: float = 0.25,
) -> dict:
    model.eval()
    y_true, y_prob = [], []
    for wav, lbl in tqdm(loader, desc=f"Eval[{stress_condition}]", leave=False):
        wav = wav.to(device, non_blocking=True)
        if stress_condition != "clean":
            wav = apply_stress_condition(wav, stress_condition, sample_rate=16000)

        if is_proposed:
            prob = model.predict_real_prob(wav, partial_alpha=partial_alpha)
        else:
            logit = model(wav)
            prob = torch.sigmoid(logit)

        y_true.extend(lbl.numpy().tolist())
        y_prob.extend(prob.cpu().numpy().tolist())

    return compute_all_metrics(np.array(y_true), np.array(y_prob), threshold=0.5)


def load_proposed_checkpoint(ckpt_path: str, device: torch.device) -> CodecFlowNet:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get("config", {})
    model = CodecFlowNet(
        n_bands=cfg.get("n_bands", 64),
        hidden_size=cfg.get("hidden_size", 48),
        feature_mode=cfg.get("feature_mode", "dual_delta"),
        temporal_mode=cfg.get("temporal_mode", "cfc"),
        use_multiscale=cfg.get("use_multiscale", True),
        use_instancenorm=cfg.get("use_instancenorm", True),
        use_attention=cfg.get("use_attention", True),
        use_2d_frontend=cfg.get("use_2d_frontend", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser(description="Benchmark CodecFlowNet vs FlowFake Baseline")
    p.add_argument("--proposed_ckpt", type=str, required=True, help="Path to best_model.pth from train_kaggle.py")
    p.add_argument("--baseline_ckpt", type=str, default=None, help="Optional FlowFake .pth checkpoint to compare")
    p.add_argument("--baseline_tanh", action="store_true", help="Set for FOR/ITW FlowFake checkpoints (which used tanh synapse)")

    p.add_argument("--asv19_root", type=str, default=None)
    p.add_argument("--for_root", type=str, default=None)
    p.add_argument("--itw_root", type=str, default=None)
    p.add_argument("--itw_csv", type=str, default=None)
    p.add_argument("--mlaad_root", type=str, default=None)
    p.add_argument("--modern_data_dir", type=str, default=None)
    p.add_argument("--extra_roots", type=str, nargs="+", default=None)
    p.add_argument("--auto_kaggle", action="store_true", help="Auto-detect dataset paths under --kaggle_input_dir")
    p.add_argument("--kaggle_input_dir", type=str, default="/kaggle/input")

    p.add_argument("--duration_s", type=float, default=4.0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_test_samples", type=int, default=2000)
    p.add_argument("--out_csv", type=str, default="benchmark_results.csv")
    p.add_argument("--run_stress_tests", action="store_true")
    p.add_argument("--run_partial_spoof", action="store_true")
    args = p.parse_args()

    if args.auto_kaggle:
        discovered = auto_discover_kaggle_roots(args.kaggle_input_dir)
        args.asv19_root = args.asv19_root or discovered["asv19"]
        args.for_root = args.for_root or discovered["for"]
        args.itw_root = args.itw_root or discovered["itw"]
        args.itw_csv = args.itw_csv or discovered["itw_csv"]
        args.mlaad_root = args.mlaad_root or discovered["mlaad"]
        print(f"[Auto-Kaggle Roots] {discovered}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proposed = load_proposed_checkpoint(args.proposed_ckpt, device)

    models_to_eval = [("CodecFlowNet (Proposed)", proposed, True)]
    if args.baseline_ckpt and os.path.exists(args.baseline_ckpt):
        baseline = BaselineFlowFakeWrapper(
            checkpoint_path=args.baseline_ckpt,
            time_steps=200,
            n_fft=512,
            hop_length=80,
            use_tanh_synapse=args.baseline_tanh,
        ).to(device).eval()
        models_to_eval.append(("FlowFake (Baseline)", baseline, False))

    # 1. Efficiency & Latency table
    print("\n=== MODEL EFFICIENCY & LATENCY ===")
    for name, m, _ in models_to_eval:
        n_params = sum(p.numel() for p in m.parameters())
        kb = model_disk_size_kb(m)
        cpu_ms = benchmark_latency(m, (1, int(16000 * args.duration_s)), device="cpu", warmup=3, runs=10)["mean_ms"]
        gpu_ms = benchmark_latency(m, (1, int(16000 * args.duration_s)), device="cuda", warmup=3, runs=10)["mean_ms"] if torch.cuda.is_available() else -1.0
        print(f"  {name:26s} | Params={n_params:,} | Disk={kb:.1f} KB | CPU={cpu_ms:.1f} ms | GPU={gpu_ms:.1f} ms")

    dataset_roots = {
        "asv19": args.asv19_root,
        "for": args.for_root,
        "itw": args.itw_root,
        "mlaad": args.mlaad_root,
    }
    if args.modern_data_dir:
        dataset_roots.update(auto_discover_modern_roots(args.modern_data_dir))
    if args.extra_roots:
        for idx_er, er in enumerate(args.extra_roots):
            er_name = os.path.basename(os.path.normpath(er)) or f"extra_{idx_er}"
            dataset_roots[er_name] = er

    rows = []
    stress_list = ["clean", "aac_6khz", "mp3_4_5khz", "phone_narrow", "noise_15db", "noise_5db"] if args.run_stress_tests else ["clean"]

    # 2. Cross-dataset & Codec Stress-Test Evaluation
    for ds_name, ds_root in dataset_roots.items():
        if not ds_root or not os.path.isdir(ds_root):
            continue
        entries = get_dataset_entries(ds_name, ds_root, split="test", itw_csv=args.itw_csv)
        ds = AudioDeepfakeDataset(entries, duration_s=args.duration_s, max_samples=args.max_test_samples, seed=42)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

        for cond in stress_list:
            for m_name, m_obj, is_prop in models_to_eval:
                res = evaluate_model(m_obj, loader, device, stress_condition=cond, is_proposed=is_prop)
                print(f"[{ds_name:6s} | {cond:12s}] {m_name:24s} -> Acc={res['acc']*100:.2f}% EER={res['eer']*100:.2f}% AUC={res['auc']*100:.2f}% F1={res['f1']*100:.2f}% ECE={res['ece']:.4f}")
                rows.append({"model": m_name, "dataset": ds_name, "condition": cond, **res})

        # 3. Partial-Spoof / Ending-Tamper Benchmark
        if args.run_partial_spoof:
            ps_ds = PartialSpoofEvalDataset(entries, duration_s=max(args.duration_s, 6.0), max_clips=min(args.max_test_samples, 1000), seed=42)
            if len(ps_ds) > 0:
                ps_loader = DataLoader(ps_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
                for m_name, m_obj, is_prop in models_to_eval:
                    res = evaluate_model(m_obj, ps_loader, device, stress_condition="clean", is_proposed=is_prop)
                    print(f"[{ds_name:6s} | partial_end ] {m_name:24s} -> Acc={res['acc']*100:.2f}% EER={res['eer']*100:.2f}% AUC={res['auc']*100:.2f}% F1={res['f1']*100:.2f}%")
                    rows.append({"model": m_name, "dataset": ds_name, "condition": "partial_ending", **res})

    if rows:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["model", "dataset", "condition", "n", "acc", "prec", "rec", "f1", "auc", "eer", "ece"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved full benchmark table to {args.out_csv}")


if __name__ == "__main__":
    main()
