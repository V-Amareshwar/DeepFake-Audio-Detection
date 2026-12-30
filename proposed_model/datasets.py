"""
Unified Dataset Loaders for Kaggle GPU Training & Cross-Domain Evaluation.

Supports:
1. ASVspoof 2019 LA ("asv19")
2. Fake-or-Real ("for")
3. In-The-Wild ("itw")
4. MLAAD ("mlaad")
5. Multi-Domain Balanced Combined Dataset ("multi")
6. Partial-Spoof / Ending-Tamper Spliced Benchmark ("PartialSpoofEvalDataset")

Label convention (matches FlowFake repo & frontend):
    1 = Real (bonafide)
    0 = Fake (spoof)
"""

import csv
import os
import random
from typing import Dict, List, Optional, Tuple

import torch
import torchaudio
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


def load_waveform_16k(path: str, target_sr: int = 16000, duration_s: float = 4.0, random_crop: bool = False) -> torch.Tensor:
    """Load audio file -> mono -> 16 kHz -> fixed-length [L] float tensor (with soundfile fallback)."""
    try:
        waveform, sr = torchaudio.load(path)
    except Exception:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32")
        waveform = torch.from_numpy(data)
        if waveform.dim() == 2:
            waveform = waveform.t()

    if waveform.dim() == 2:
        waveform = waveform.mean(dim=0)
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)

    target_len = int(target_sr * duration_s)
    cur_len = waveform.shape[-1]
    if cur_len < target_len:
        waveform = torch.nn.functional.pad(waveform, (0, target_len - cur_len))
    elif cur_len > target_len:
        if random_crop:
            start = random.randint(0, cur_len - target_len)
            waveform = waveform[start : start + target_len]
        else:
            waveform = waveform[:target_len]
    return waveform.float()


def auto_discover_kaggle_roots(input_root: str = "/kaggle/input") -> Dict[str, Optional[str]]:
    """Automatically locate ASV19, FoR, ITW, and MLAAD dataset roots under /kaggle/input."""
    found: Dict[str, Optional[str]] = {
        "asv19": None,
        "for": None,
        "itw": None,
        "itw_csv": None,
        "mlaad": None,
    }
    if not os.path.isdir(input_root):
        return found

    for cur_root, dirs, files in os.walk(input_root):
        # Stop descending too deep into audio folders
        depth = cur_root.replace(input_root, "").count(os.sep)
        if depth > 5:
            dirs[:] = []
            continue

        if found["asv19"] is None and "ASVspoof2019_LA_cm_protocols" in dirs:
            found["asv19"] = cur_root
            dirs[:] = []
            continue

        if found["itw_csv"] is None and "meta.csv" in files and ("wild" in cur_root.lower() or "itw" in cur_root.lower()):
            found["itw_csv"] = os.path.join(cur_root, "meta.csv")
            # Audio files may live in cur_root/release_in_the_wild or cur_root itself
            rel_dir = os.path.join(cur_root, "release_in_the_wild")
            found["itw"] = rel_dir if os.path.isdir(rel_dir) else cur_root
            continue

        if found["for"] is None and {"training", "validation", "testing"}.issubset(set(dirs)):
            if os.path.isdir(os.path.join(cur_root, "training", "real")):
                found["for"] = cur_root
                dirs[:] = []
                continue

        if found["mlaad"] is None and {"train", "val", "test"}.issubset(set(dirs)):
            if os.path.isdir(os.path.join(cur_root, "train", "real")):
                found["mlaad"] = cur_root
                dirs[:] = []
                continue

    return found


def _collect_asv19_entries(la_root: str, split: str) -> List[Tuple[str, int]]:
    split_map = {"train": "train", "val": "dev", "dev": "dev", "test": "eval", "eval": "eval"}
    la_split = split_map[split]
    suffix = "trn" if la_split == "train" else "trl"
    proto = os.path.join(la_root, "ASVspoof2019_LA_cm_protocols", f"ASVspoof2019.LA.cm.{la_split}.{suffix}.txt")
    if not os.path.exists(proto):
        raise FileNotFoundError(f"ASVspoof19 protocol not found: {proto}")

    flac_dir = os.path.join(la_root, f"ASVspoof2019_LA_{la_split}", "flac")
    entries: List[Tuple[str, int]] = []
    with open(proto, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                file_id, key = parts[1], parts[4]
                label = 1 if key == "bonafide" else 0
                fpath = os.path.join(flac_dir, f"{file_id}.flac")
                if os.path.exists(fpath):
                    entries.append((fpath, label))
    return entries


def _collect_for_entries(for_root: str, split: str) -> List[Tuple[str, int]]:
    split_map = {"train": "training", "val": "validation", "test": "testing"}
    cur_split = split_map.get(split, split)
    splits = ["training", "validation", "testing"] if cur_split == "all" else [cur_split]
    entries: List[Tuple[str, int]] = []
    for sp in splits:
        for lbl_name, lbl in [("real", 1), ("fake", 0)]:
            cdir = os.path.join(for_root, sp, lbl_name)
            if not os.path.isdir(cdir):
                continue
            for root, _, files in os.walk(cdir):
                for fn in sorted(files):
                    if fn.lower().endswith((".wav", ".flac", ".mp3")):
                        entries.append((os.path.join(root, fn), lbl))
    return entries


def _collect_mlaad_entries(mlaad_root: str, split: str) -> List[Tuple[str, int]]:
    splits = ["train", "val", "test"] if split == "all" else [split]
    entries: List[Tuple[str, int]] = []
    for sp in splits:
        for lbl_name, lbl in [("real", 1), ("fake", 0)]:
            cdir = os.path.join(mlaad_root, sp, lbl_name)
            if not os.path.isdir(cdir):
                continue
            for root, _, files in os.walk(cdir):
                for fn in sorted(files):
                    if fn.lower().endswith((".wav", ".flac", ".mp3")):
                        entries.append((os.path.join(root, fn), lbl))
    return entries


def _collect_itw_entries(itw_root: str, split: str, csv_path: Optional[str] = None, seed: int = 42) -> List[Tuple[str, int]]:
    if csv_path is None:
        cand1 = os.path.join(itw_root, "meta.csv")
        cand2 = os.path.join(os.path.dirname(itw_root), "meta.csv")
        csv_path = cand1 if os.path.exists(cand1) else cand2
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"ITW meta.csv not found near {itw_root}")

    all_entries: List[Tuple[str, int]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            fval = r.get("file")
            lval = r.get("label")
            if not fval or not lval or fval.lower().endswith(".txt"):
                continue
            s = lval.strip().lower().replace("-", "").replace(" ", "")
            if s == "spoof":
                lbl, folder = 0, "fake"
            elif s in ("bonafide", "bonafied"):
                lbl, folder = 1, "real"
            else:
                continue

            # Support both direct root/file and root/{real,fake}/file layouts
            p1 = os.path.join(itw_root, fval)
            p2 = os.path.join(itw_root, folder, os.path.basename(fval))
            fpath = p1 if os.path.exists(p1) else p2
            if os.path.exists(fpath):
                all_entries.append((fpath, lbl))

    if split == "all":
        return all_entries

    files = [e[0] for e in all_entries]
    labels = [e[1] for e in all_entries]
    tr_val_f, te_f, tr_val_l, te_l = train_test_split(files, labels, test_size=0.2, random_state=seed, stratify=labels)
    tr_f, va_f, tr_l, va_l = train_test_split(tr_val_f, tr_val_l, test_size=0.2, random_state=seed, stratify=tr_val_l)

    if split == "train":
        return list(zip(tr_f, tr_l))
    if split == "val":
        return list(zip(va_f, va_l))
    return list(zip(te_f, te_l))


def get_dataset_entries(name: str, root: str, split: str = "train", itw_csv: Optional[str] = None) -> List[Tuple[str, int]]:
    name = name.lower()
    if name == "asv19":
        return _collect_asv19_entries(root, split)
    if name == "for":
        return _collect_for_entries(root, split)
    if name == "mlaad":
        return _collect_mlaad_entries(root, split)
    if name == "itw":
        return _collect_itw_entries(root, split, csv_path=itw_csv)
    raise ValueError(f"Unknown dataset name: {name}")


class AudioDeepfakeDataset(Dataset):
    """Unified waveform dataset returning (waveform [L], label int) at 16 kHz."""

    def __init__(
        self,
        entries: List[Tuple[str, int]],
        target_sr: int = 16000,
        duration_s: float = 4.0,
        random_crop: bool = False,
        max_samples: Optional[int] = None,
        seed: int = 42,
    ):
        if max_samples is not None and len(entries) > max_samples:
            rng = random.Random(seed)
            real = [e for e in entries if e[1] == 1]
            fake = [e for e in entries if e[1] == 0]
            half = max_samples // 2
            rng.shuffle(real)
            rng.shuffle(fake)
            entries = real[:half] + fake[:half]
            rng.shuffle(entries)

        self.entries = entries
        self.target_sr = target_sr
        self.duration_s = duration_s
        self.random_crop = random_crop

    def __len__(self) -> int:
        return len(self.entries)

    def class_counts(self) -> Tuple[int, int]:
        real = sum(1 for _, y in self.entries if y == 1)
        fake = len(self.entries) - real
        return real, fake

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.entries[idx]
        w = load_waveform_16k(path, self.target_sr, self.duration_s, random_crop=self.random_crop)
        return w, torch.tensor(label, dtype=torch.float32)


def make_balanced_multi_domain_entries(
    roots: Dict[str, str],
    split: str = "train",
    per_dataset_cap: int = 12000,
    itw_csv: Optional[str] = None,
    seed: int = 42,
) -> List[Tuple[str, int]]:
    """Combine multiple datasets equally so no single synthesis family dominates."""
    rng = random.Random(seed)
    combined: List[Tuple[str, int]] = []
    for ds_name, ds_root in roots.items():
        if not ds_root or not os.path.isdir(ds_root):
            continue
        entries = get_dataset_entries(ds_name, ds_root, split=split, itw_csv=itw_csv)
        real = [e for e in entries if e[1] == 1]
        fake = [e for e in entries if e[1] == 0]
        half = min(per_dataset_cap // 2, len(real), len(fake))
        rng.shuffle(real)
        rng.shuffle(fake)
        picked = real[:half] + fake[:half]
        print(f"  [Multi-Domain] {ds_name} ({split}): {half} real + {half} fake = {len(picked)}")
        combined.extend(picked)
    rng.shuffle(combined)
    return combined


class PartialSpoofEvalDataset(Dataset):
    """
    Reproducible Partial-Spoof / Ending-Tamper Benchmark.
    Builds test clips where half are fully Real (label=1), and half have an AI-generated
    splice injected at the ENDING (last 25%-50% of the clip, label=0).
    Tests whether a model catches ending fakes instead of drowning them out via averaging.
    """

    def __init__(
        self,
        entries: List[Tuple[str, int]],
        target_sr: int = 16000,
        duration_s: float = 6.0,
        max_clips: int = 1000,
        seed: int = 42,
    ):
        rng = random.Random(seed)
        reals = [p for p, y in entries if y == 1]
        fakes = [p for p, y in entries if y == 0]
        rng.shuffle(reals)
        rng.shuffle(fakes)

        n_pairs = min(max_clips // 2, len(reals) // 2, len(fakes))
        self.samples: List[Tuple[str, Optional[str], float, int]] = []
        for i in range(n_pairs):
            # Pure real clip
            self.samples.append((reals[i], None, 1.0, 1))
            # Partially spoofed clip: real start + fake ending (last 25%-45%)
            splice_ratio = rng.uniform(0.55, 0.75)
            self.samples.append((reals[n_pairs + i], fakes[i], splice_ratio, 0))

        self.target_sr = target_sr
        self.duration_s = duration_s

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        real_path, fake_path, splice_ratio, label = self.samples[idx]
        w_real = load_waveform_16k(real_path, self.target_sr, self.duration_s, random_crop=False)
        if fake_path is None:
            return w_real, torch.tensor(label, dtype=torch.float32)

        w_fake = load_waveform_16k(fake_path, self.target_sr, self.duration_s, random_crop=False)
        cut = int(w_real.size(-1) * splice_ratio)
        # Smooth 10ms crossfade at splice boundary to avoid trivial click artifact
        fade = min(160, cut, w_real.size(-1) - cut)
        spliced = w_real.clone()
        spliced[cut:] = w_fake[cut:]
        if fade > 0:
            alpha = torch.linspace(0.0, 1.0, fade)
            spliced[cut - fade : cut] = (1.0 - alpha) * w_real[cut - fade : cut] + alpha * w_fake[cut - fade : cut]
        return spliced, torch.tensor(label, dtype=torch.float32)
