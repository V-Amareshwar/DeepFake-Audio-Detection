"""
Kaggle GPU Training Script for CodecFlowNet (Proposed Paper Model).

Supports:
1. Single-dataset cross-domain training (for fair comparison with FlowFake Table 1):
   e.g. --train_dataset mlaad --mlaad_root /kaggle/input/...
2. Leave-One-Dataset-Out & Multi-Domain balanced training:
   e.g. --train_dataset multi --asv19_root ... --for_root ... --itw_root ... --mlaad_root ...
3. Full Ablation toggles:
   --feature_mode {mel,lfcc,dual,dual_delta}
   --temporal_mode {cfc,rk4_ltc}
   --no_multiscale / --no_instancenorm / --no_attention / --no_augment
4. Partial-spoof / ending-tamper mixed training (--partial_spoof_prob 0.25) so the
   segment-localization head explicitly learns to catch fake endings.
"""

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from proposed_model.augmentations import CodecChannelAugment
from proposed_model.datasets import (
    AudioDeepfakeDataset,
    auto_discover_kaggle_roots,
    auto_discover_modern_roots,
    get_dataset_entries,
    make_balanced_multi_domain_entries,
)
from proposed_model.metrics import benchmark_latency, compute_all_metrics, model_disk_size_kb
from proposed_model.model import CodecFlowNet


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mix_partial_spoof_batch(
    waveforms: torch.Tensor,
    labels: torch.Tensor,
    prob: float = 0.25,
) -> tuple:
    """
    Create realistic partially-spoofed samples inside a training batch by splicing
    the ending (last 20%-50%) of a real sample with a fake sample from the same batch.
    Returns (new_waveforms, clip_labels, segment_target_mask_fn_params).
    """
    B, L = waveforms.shape
    new_w = waveforms.clone()
    new_lbl = labels.clone()
    # Normalized splice cut position in [0, 1]; 1.0 means no fake splice
    cut_ratios = torch.ones(B, device=waveforms.device)

    real_idx = torch.where(labels > 0.5)[0]
    fake_idx = torch.where(labels < 0.5)[0]
    if len(real_idx) == 0 or len(fake_idx) == 0 or prob <= 0.0:
        return new_w, new_lbl, cut_ratios

    for idx in real_idx:
        if random.random() < prob:
            donor = fake_idx[random.randint(0, len(fake_idx) - 1)]
            ratio = random.uniform(0.45, 0.80)
            cut = int(L * ratio)
            fade = min(160, cut, L - cut)
            w_r = waveforms[idx]
            w_f = waveforms[donor]
            mixed = w_r.clone()
            mixed[cut:] = w_f[cut:]
            if fade > 0:
                alpha = torch.linspace(0.0, 1.0, fade, device=waveforms.device)
                mixed[cut - fade : cut] = (1.0 - alpha) * w_r[cut - fade : cut] + alpha * w_f[cut - fade : cut]
            new_w[idx] = mixed
            new_lbl[idx] = 0.0  # Clip now contains synthetic speech
            cut_ratios[idx] = ratio

    return new_w, new_lbl, cut_ratios


def compute_joint_loss(
    outputs: dict,
    clip_labels: torch.Tensor,
    cut_ratios: torch.Tensor,
    pos_weight: torch.Tensor = None,
    seg_loss_weight: float = 0.35,
    label_smooth: float = 0.03,
) -> torch.Tensor:
    """
    Joint Clip-Level + Segment-Level Supervision with dynamic post-splice class weighting
    and gentle label smoothing for calibrated out-of-distribution probabilities.
    """
    clip_logit = outputs["clip_logit"]
    seg_logits = outputs["segment_logits"]  # [B, T']
    B, T_seg = seg_logits.shape

    # Recompute exact batch balance AFTER partial-spoof splicing so real/fake odds remain 1:1
    n_pos = float((clip_labels > 0.5).sum().item())
    n_neg = float((clip_labels <= 0.5).sum().item())
    dyn_pw = torch.tensor([min(4.0, max(0.25, n_neg / max(n_pos, 1.0)))], device=clip_logit.device)

    smooth_clip = clip_labels * (1.0 - 2.0 * label_smooth) + label_smooth
    clip_loss = F.binary_cross_entropy_with_logits(clip_logit, smooth_clip, pos_weight=dyn_pw)

    # Build segment-level targets [B, T']
    t_grid = torch.linspace(0.0, 1.0, T_seg, device=seg_logits.device).unsqueeze(0).expand(B, T_seg)
    seg_targets = torch.zeros_like(seg_logits)
    for i in range(B):
        if clip_labels[i] > 0.5:
            seg_targets[i] = 1.0
        elif cut_ratios[i] < 0.99:
            seg_targets[i] = (t_grid[i] < cut_ratios[i]).float()
        else:
            seg_targets[i] = 0.0

    smooth_seg = seg_targets * (1.0 - 2.0 * label_smooth) + label_smooth
    seg_loss = F.binary_cross_entropy_with_logits(seg_logits, smooth_seg)

    # Mild worst-segment constraint to localize spliced fake endings without over-penalizing stops
    min_seg_logit, _ = seg_logits.min(dim=1)
    worst_loss = F.binary_cross_entropy_with_logits(min_seg_logit, smooth_clip, pos_weight=dyn_pw)

    return clip_loss + seg_loss_weight * seg_loss + 0.15 * worst_loss


@torch.no_grad()
def evaluate_loader(model: CodecFlowNet, loader: DataLoader, device: torch.device, partial_alpha: float = 0.25) -> dict:
    model.eval()
    y_true, y_prob = [], []
    for wav, lbl in tqdm(loader, desc="Eval", leave=False):
        wav = wav.to(device, non_blocking=True)
        combined_p = model.predict_real_prob(wav, partial_alpha=partial_alpha)
        y_true.extend(lbl.numpy().tolist())
        y_prob.extend(combined_p.cpu().numpy().tolist())
    return compute_all_metrics(np.array(y_true), np.array(y_prob), threshold=0.5)


def train_one_seed(args, seed: int):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.auto_kaggle:
        discovered = auto_discover_kaggle_roots(args.kaggle_input_dir)
        args.asv19_root = args.asv19_root or discovered["asv19"]
        args.for_root = args.for_root or discovered["for"]
        args.itw_root = args.itw_root or discovered["itw"]
        args.itw_csv = args.itw_csv or discovered["itw_csv"]
        args.mlaad_root = args.mlaad_root or discovered["mlaad"]
        print(f"[Auto-Kaggle Roots] {discovered}")

    roots = {
        "asv19": args.asv19_root,
        "for": args.for_root,
        "itw": args.itw_root,
        "mlaad": args.mlaad_root,
    }
    if args.modern_data_dir:
        modern_found = auto_discover_modern_roots(args.modern_data_dir)
        roots.update(modern_found)
        print(f"[Auto-Modern Roots] {modern_found}")
    if args.extra_roots:
        for idx_er, er in enumerate(args.extra_roots):
            er_name = os.path.basename(os.path.normpath(er)) or f"extra_{idx_er}"
            roots[er_name] = er

    if args.train_dataset == "multi":
        selected_roots = {k: v for k, v in roots.items() if v}
        train_entries = make_balanced_multi_domain_entries(
            selected_roots,
            "train",
            args.per_dataset_cap,
            min_dataset_samples=args.min_dataset_samples,
            itw_csv=args.itw_csv,
            seed=seed,
        )
        val_entries = make_balanced_multi_domain_entries(
            selected_roots,
            "val",
            max(args.per_dataset_cap // 4, 2000),
            min_dataset_samples=0,
            itw_csv=args.itw_csv,
            seed=seed,
        )
    else:
        ds_root = roots[args.train_dataset]
        if not ds_root:
            raise ValueError(f"Root path for --train_dataset {args.train_dataset} must be provided.")
        train_entries = get_dataset_entries(args.train_dataset, ds_root, split="train", itw_csv=args.itw_csv)
        val_entries = get_dataset_entries(args.train_dataset, ds_root, split="val", itw_csv=args.itw_csv)

    train_ds = AudioDeepfakeDataset(train_entries, duration_s=args.duration_s, random_crop=True, max_samples=args.max_train_samples, seed=seed)
    val_ds = AudioDeepfakeDataset(val_entries, duration_s=args.duration_s, random_crop=False, max_samples=args.max_val_samples, seed=seed)

    real_cnt, fake_cnt = train_ds.class_counts()
    pos_weight_val = float(fake_cnt) / max(float(real_cnt), 1.0)
    print(f"[Seed {seed}] Train: {len(train_ds)} ({real_cnt} real, {fake_cnt} fake, pos_weight={pos_weight_val:.2f}) | Val: {len(val_ds)}")

    num_workers = 0 if os.name == "nt" else args.num_workers
    dl_extra = {"persistent_workers": True, "prefetch_factor": 4} if num_workers > 0 else {}
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True, **dl_extra)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, **dl_extra)

    model = CodecFlowNet(
        sample_rate=16000,
        n_fft=512,
        hop_length=160,
        n_bands=args.n_bands,
        hidden_size=args.hidden_size,
        feature_mode=args.feature_mode,
        temporal_mode=args.temporal_mode,
        use_multiscale=not args.no_multiscale,
        use_instancenorm=not args.no_instancenorm,
        use_attention=not args.no_attention,
        use_2d_frontend=args.use_2d_frontend,
    ).to(device)
    if args.resume_ckpt and os.path.exists(args.resume_ckpt):
        r_ckpt = torch.load(args.resume_ckpt, map_location=device)
        model.load_state_dict(r_ckpt["model_state_dict"])
        print(f"[Warm-Start] Loaded weights from {args.resume_ckpt}")

    augmenter = CodecChannelAugment().to(device)
    if args.no_augment:
        augmenter.eval()
    else:
        augmenter.train()

    n_params = model.count_parameters()
    size_kb = model_disk_size_kb(model)
    print(f"[Model] CodecFlowNet | params={n_params:,} | size={size_kb:.1f} KB | feature={args.feature_mode} | temporal={args.temporal_mode} | 2d_dualrate={args.use_2d_frontend}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    pos_weight = torch.tensor([pos_weight_val], device=device)

    run_dir = os.path.join(args.save_dir, f"{args.run_name}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    log_csv = os.path.join(run_dir, "train_log.csv")
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", "train_loss", "val_acc", "val_eer", "val_auc", "val_f1", "val_ece", "epoch_s"])

    best_eer = 1.0
    best_ckpt = os.path.join(run_dir, "best_model.pth")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        steps = 0

        for wav, lbl in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            wav = wav.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)

            if args.partial_spoof_prob > 0:
                wav, lbl, cut_ratios = mix_partial_spoof_batch(wav, lbl, prob=args.partial_spoof_prob)
            else:
                cut_ratios = torch.ones(wav.size(0), device=device)

            if not args.no_augment:
                wav = augmenter(wav)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model.forward_with_details(wav)
                loss = compute_joint_loss(outputs, lbl, cut_ratios, pos_weight=pos_weight)

            if not torch.isfinite(loss):
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = total_loss / max(steps, 1)
        val_m = evaluate_loader(model, val_loader, device, partial_alpha=args.partial_alpha)
        dt = time.time() - t0

        cur_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | loss={avg_loss:.4f} | "
            f"Val Acc={val_m['acc']*100:.2f}% EER={val_m['eer']*100:.2f}% AUC={val_m['auc']*100:.2f}% F1={val_m['f1']*100:.2f}% ECE={val_m['ece']:.4f}"
        )

        with open(log_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{cur_lr:.7f}", f"{avg_loss:.5f}", val_m["acc"], val_m["eer"], val_m["auc"], val_m["f1"], val_m["ece"], f"{dt:.1f}"])

        if val_m["eer"] <= best_eer:
            best_eer = val_m["eer"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "n_bands": args.n_bands,
                        "hidden_size": args.hidden_size,
                        "feature_mode": args.feature_mode,
                        "temporal_mode": args.temporal_mode,
                        "use_multiscale": not args.no_multiscale,
                        "use_instancenorm": not args.no_instancenorm,
                        "use_attention": not args.no_attention,
                        "use_2d_frontend": args.use_2d_frontend,
                        "duration_s": args.duration_s,
                    },
                    "best_val_metrics": val_m,
                },
                best_ckpt,
            )

    # Save CPU latency benchmark & metadata summary
    cpu_lat = benchmark_latency(model, input_shape=(1, int(16000 * args.duration_s)), device="cpu", warmup=3, runs=10)
    summary = {
        "seed": seed,
        "params": n_params,
        "disk_kb": size_kb,
        "best_val_eer": best_eer,
        "cpu_latency_ms": cpu_lat["mean_ms"],
        "config": vars(args),
    }
    with open(os.path.join(run_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Done] Saved best checkpoint ({best_eer*100:.2f}% val EER) -> {best_ckpt}")


def parse_args():
    p = argparse.ArgumentParser(description="Train CodecFlowNet on Kaggle GPU")
    p.add_argument("--train_dataset", type=str, default="multi", choices=["asv19", "for", "itw", "mlaad", "multi"])
    p.add_argument("--asv19_root", type=str, default=None)
    p.add_argument("--for_root", type=str, default=None)
    p.add_argument("--itw_root", type=str, default=None)
    p.add_argument("--itw_csv", type=str, default=None)
    p.add_argument("--mlaad_root", type=str, default=None)
    p.add_argument("--modern_data_dir", type=str, default=None, help="Directory holding extra {train,val}/{real,fake} subdatasets")
    p.add_argument("--extra_roots", type=str, nargs="+", default=None, help="Explicit extra {train,val}/{real,fake} roots")
    p.add_argument("--auto_kaggle", action="store_true", help="Auto-detect dataset paths under --kaggle_input_dir")
    p.add_argument("--kaggle_input_dir", type=str, default="/kaggle/input")
    p.add_argument("--save_dir", type=str, default="checkpoints_proposed")
    p.add_argument("--run_name", type=str, default="codecflow_default")
    p.add_argument("--resume_ckpt", type=str, default=None, help="Optional checkpoint path to warm-start from")

    p.add_argument("--duration_s", type=float, default=4.0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--per_dataset_cap", type=int, default=12000)
    p.add_argument("--min_dataset_samples", type=int, default=4000, help="Upsample smaller modern domains in multi-domain mix")
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=4000)

    # Architecture & ablation knobs
    p.add_argument("--n_bands", type=int, default=64)
    p.add_argument("--hidden_size", type=int, default=48)
    p.add_argument("--feature_mode", type=str, default="dual_delta", choices=["mel", "lfcc", "dual", "dual_delta", "dual_delta_all"])
    p.add_argument("--temporal_mode", type=str, default="cfc", choices=["cfc", "rk4_ltc"])
    p.add_argument("--use_2d_frontend", action="store_true", help="Enable 2D spectro-temporal stem + dual-rate fusion (v2)")
    p.add_argument("--no_multiscale", action="store_true")
    p.add_argument("--no_instancenorm", action="store_true")
    p.add_argument("--no_attention", action="store_true")
    p.add_argument("--no_augment", action="store_true")
    p.add_argument("--partial_spoof_prob", type=float, default=0.25)
    p.add_argument("--partial_alpha", type=float, default=0.25)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    for s in args.seeds:
        train_one_seed(args, s)
