# Kaggle GPU Training & Paper Benchmark Guide (`CodecFlowNet`)

This folder implements the proposed **CodecFlowNet** architecture designed to improve on FlowFake (`arXiv:2606.19579v1`) across:
- **Dual-Stream Features (`LFCC + Log-Mel + Delta`)** preserving high-frequency vocoder cues
- **Multi-Scale Dilated SE-CNN with `InstanceNorm1d`** (volume/length-invariant, 4× temporal downsampling)
- **Bidirectional Closed-form Continuous-time (`BiCfC`) Liquid Layer** (no slow RK4 loop; full-clip scanning)
- **Attentive Statistics Pooling + Segment-Level Anomaly Localization** (catches ending/partial deepfakes)
- **On-the-fly Codec & Channel Augmentation** (MP3/AAC/Opus/telephone/noise robustness)

---

## 1. Upload / Setup on Kaggle
1. Push or upload the `proposed_model/` folder to Kaggle (or clone your GitHub repo inside a Kaggle Notebook):
   ```bash
   !git clone https://github.com/V-Amareshwar/DeepFake-Audio-Detection.git
   %cd DeepFake-Audio-Detection
   ```
2. Attach your 4 Kaggle datasets (`ASVspoof 2019 LA`, `Fake-or-Real`, `In-The-Wild`, `MLAAD`) and note their `/kaggle/input/...` paths.

---

## 2. Experiment A — Multi-Domain Codec-Robust Training (Main Proposed Model)
Trains one unified lightweight model across all 4 datasets with codec augmentation and partial-spoof ending detection:
```bash
!python -m proposed_model.train_kaggle \
  --train_dataset multi \
  --asv19_root "/kaggle/input/<ASV19_PATH>/LA" \
  --for_root   "/kaggle/input/<FOR_PATH>/for-2seconds" \
  --itw_root   "/kaggle/input/<ITW_PATH>/release_in_the_wild" \
  --mlaad_root "/kaggle/input/<MLAAD_PATH>" \
  --duration_s 4.0 --batch_size 64 --epochs 20 --seeds 42 43 44 \
  --run_name codecflow_multi
```

---

## 3. Experiment B — Cross-Dataset Generalization (Fair Comparison vs FlowFake Table 1)
Example: Train **only on MLAAD**, then evaluate unseen on **ASV19, FoR, ITW** (repeat for each source dataset):
```bash
!python -m proposed_model.train_kaggle \
  --train_dataset mlaad \
  --mlaad_root "/kaggle/input/<MLAAD_PATH>" \
  --duration_s 4.0 --batch_size 64 --epochs 20 --seeds 42 43 44 \
  --run_name codecflow_mlaad_only
```

---

## 4. Experiment C — Benchmark, Codec Stress Tests & Partial-Ending Deepfake Test
Compares your trained `CodecFlowNet` directly against `MLAAD_Trained_Model.pth` (or `ITW_Trained_Model.pth` with `--baseline_tanh`) across clean, AAC, MP3, phone narrowband, noisy SNR, and ending-tamper clips:
```bash
!python -m proposed_model.eval_benchmark \
  --proposed_ckpt checkpoints_proposed/codecflow_multi_seed42/best_model.pth \
  --baseline_ckpt MLAAD_Trained_Model.pth \
  --asv19_root "/kaggle/input/<ASV19_PATH>/LA" \
  --for_root   "/kaggle/input/<FOR_PATH>/for-2seconds" \
  --itw_root   "/kaggle/input/<ITW_PATH>/release_in_the_wild" \
  --mlaad_root "/kaggle/input/<MLAAD_PATH>" \
  --run_stress_tests \
  --run_partial_spoof \
  --out_csv paper_results_table.csv
```

---

## 5. Experiment D — Ablation Study Commands (For Your Paper's Ablation Table)
Run with `--train_dataset mlaad` (or `multi`) and flip one module at a time:
1. **Mel-only baseline:** `--feature_mode mel --no_multiscale --no_instancenorm --no_attention --no_augment --temporal_mode rk4_ltc`
2. **+ Dual LFCC+Delta features:** `--feature_mode dual_delta --no_multiscale --no_instancenorm --no_attention --no_augment --temporal_mode rk4_ltc`
3. **+ Multi-scale SE + InstanceNorm:** `--feature_mode dual_delta --no_attention --no_augment --temporal_mode rk4_ltc`
4. **+ CfC Liquid + Attention Pooling:** `--feature_mode dual_delta --no_augment --temporal_mode cfc`
5. **Full Proposed (with Codec Augment + Partial-Spoof):** `--feature_mode dual_delta --temporal_mode cfc`
