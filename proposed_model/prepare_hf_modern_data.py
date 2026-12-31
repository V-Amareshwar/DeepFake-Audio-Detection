"""
Download and prepare Indian-accent & modern 2024-2026 TTS datasets from Hugging Face
into balanced `{train,val}/{real,fake}` WAV folders for Kaggle GPU training.

Datasets pulled (all public, gated=False — zero HF login required):
1. SherryT997/IndicTTS-Deepfake-Challenge-Data (train split: 16 Indian languages + Indian English)
2. VishalTheHuman/Common_Voice_Indian_Accent (real Indian-accented English clips)
3. garystafford/deepfake-audio-detection (YouTube real vs. ElevenLabs, Speechify, Hume, Kokoro, Polly)
"""

import argparse
import io
import os
import random
from typing import Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio


def _decode_hf_audio(audio_dict: dict, target_sr: int = 16000, resamplers: dict = None) -> Tuple[np.ndarray, int]:
    """Decode HF Audio(decode=False) bytes robustly across WAV/FLAC/MP3/OGG."""
    raw_bytes = audio_dict.get("bytes")
    w = None
    sr = None
    if raw_bytes is not None:
        try:
            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            w = torch.from_numpy(data)
            if w.dim() == 2:
                w = w.t()
        except Exception:
            import av
            container = av.open(io.BytesIO(raw_bytes))
            stream = next(s for s in container.streams if s.type == "audio")
            sr = stream.rate or stream.sample_rate
            frames = []
            for packet in container.demux(stream):
                for frame in packet.decode():
                    arr = frame.to_ndarray()
                    if arr.dtype == np.int16:
                        arr = arr.astype(np.float32) / 32768.0
                    elif arr.dtype == np.int32:
                        arr = arr.astype(np.float32) / 2147483648.0
                    else:
                        arr = arr.astype(np.float32)
                    frames.append(torch.from_numpy(arr))
            container.close()
            w = torch.cat(frames, dim=-1)
    elif audio_dict.get("path") and os.path.exists(audio_dict["path"]):
        data, sr = sf.read(audio_dict["path"], dtype="float32")
        w = torch.from_numpy(data)
        if w.dim() == 2:
            w = w.t()
    else:
        raise ValueError("Missing audio bytes and file path")

    if w.dim() == 2:
        w = w.mean(dim=0)
    if sr != target_sr:
        if resamplers is not None:
            if sr not in resamplers:
                resamplers[sr] = torchaudio.transforms.Resample(sr, target_sr)
            w = resamplers[sr](w)
        else:
            w = torchaudio.transforms.Resample(sr, target_sr)(w)
        sr = target_sr
    return w.numpy().astype(np.float32), sr


def _save_wav(out_dir: str, split: str, label_name: str, fname: str, wav: np.ndarray, sr: int = 16000):
    dst_dir = os.path.join(out_dir, split, label_name)
    os.makedirs(dst_dir, exist_ok=True)
    sf.write(os.path.join(dst_dir, fname), wav, sr)


def _pick_split(rng: random.Random, val_ratio: float, test_ratio: float) -> str:
    r = rng.random()
    if r < test_ratio:
        return "test"
    if r < (test_ratio + val_ratio):
        return "val"
    return "train"


def prepare_indictts_and_indian_accent(
    out_root: str,
    indictts_real_cap: int = 2500,
    indictts_fake_cap: int = 3500,
    indian_cv_real_cap: int = 1000,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
):
    """Build balanced Indian-language & Indian-English dataset (3500 real + 3500 fake)."""
    from datasets import Audio, load_dataset

    rng = random.Random(seed)
    suite_dir = os.path.join(out_root, "indian_accent_suite")
    marker = os.path.join(suite_dir, ".done")
    if os.path.exists(marker):
        print(f"[Skip] {suite_dir} already prepared.")
        return suite_dir

    print("[1/2] Streaming SherryT997/IndicTTS-Deepfake-Challenge-Data (train split, shuffled across all 16 languages)...")
    ds = load_dataset("SherryT997/IndicTTS-Deepfake-Challenge-Data", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    ds = ds.cast_column("audio", Audio(decode=False))

    real_saved, fake_saved = 0, 0
    resamplers = {}
    for idx, row in enumerate(ds):
        lbl = row.get("is_tts", -1)
        if lbl not in (0, 1):
            continue
        if lbl == 0 and real_saved >= indictts_real_cap:
            if fake_saved >= indictts_fake_cap:
                break
            continue
        if lbl == 1 and fake_saved >= indictts_fake_cap:
            if real_saved >= indictts_real_cap:
                break
            continue

        try:
            wav, sr = _decode_hf_audio(row["audio"], resamplers=resamplers)
        except Exception:
            continue

        if len(wav) < int(0.6 * sr):
            continue

        split = _pick_split(rng, val_ratio, test_ratio)
        lang = str(row.get("language", "ind")).replace(" ", "_")
        if lbl == 0:
            _save_wav(suite_dir, split, "real", f"indictts_{lang}_r_{real_saved:05d}.wav", wav, sr)
            real_saved += 1
        else:
            _save_wav(suite_dir, split, "fake", f"indictts_{lang}_f_{fake_saved:05d}.wav", wav, sr)
            fake_saved += 1

        if (real_saved + fake_saved) % 1000 == 0:
            print(f"   IndicTTS progress: real={real_saved}/{indictts_real_cap}, fake={fake_saved}/{indictts_fake_cap}")

    print("[2/2] Streaming VishalTheHuman/Common_Voice_Indian_Accent (real Indian English)...")
    cv = load_dataset("VishalTheHuman/Common_Voice_Indian_Accent", split="train", streaming=True)
    cv = cv.shuffle(seed=seed, buffer_size=2000)
    cv = cv.cast_column("audio", Audio(decode=False))
    cv_saved = 0
    for row in cv:
        if cv_saved >= indian_cv_real_cap:
            break
        try:
            wav, sr = _decode_hf_audio(row["audio"], resamplers=resamplers)
        except Exception:
            continue
        if len(wav) < int(0.6 * sr):
            continue
        split = _pick_split(rng, val_ratio, test_ratio)
        _save_wav(suite_dir, split, "real", f"cv_in_en_r_{cv_saved:05d}.wav", wav, sr)
        cv_saved += 1

    assert real_saved > 0 and fake_saved > 0, f"IndicTTS preparation failed: real={real_saved}, fake={fake_saved}"
    if indian_cv_real_cap > 0 and cv_saved == 0:
        raise RuntimeError("Failed to decode any samples from Common_Voice_Indian_Accent")

    with open(marker, "w", encoding="utf-8") as f:
        f.write(f"indictts_real={real_saved},cv_real={cv_saved},indictts_fake={fake_saved}\n")
    print(f"[Done] indian_accent_suite: real={real_saved + cv_saved}, fake={fake_saved} -> {suite_dir}")
    return suite_dir


def prepare_modern_tts(out_root: str, val_ratio: float = 0.10, test_ratio: float = 0.10, seed: int = 42):
    """Download garystafford/deepfake-audio-detection (ElevenLabs, Speechify, Hume, Kokoro, Polly vs YouTube)."""
    from datasets import Audio, load_dataset

    rng = random.Random(seed)
    mod_dir = os.path.join(out_root, "modern_tts_suite")
    marker = os.path.join(mod_dir, ".done")
    if os.path.exists(marker):
        print(f"[Skip] {mod_dir} already prepared.")
        return mod_dir

    print("[Modern TTS] Loading garystafford/deepfake-audio-detection...")
    ds = load_dataset("garystafford/deepfake-audio-detection", split="train")
    ds = ds.cast_column("audio", Audio(decode=False))

    real_cnt, fake_cnt = 0, 0
    resamplers = {}
    for idx, row in enumerate(ds):
        try:
            wav, sr = _decode_hf_audio(row["audio"], resamplers=resamplers)
        except Exception:
            continue
        if len(wav) < int(0.5 * sr):
            continue

        # Detect label schema dynamically (usually int/ClassLabel 0=real, 1=fake or 'label'/'is_fake')
        raw_lbl = row.get("label", row.get("is_fake", None))
        if isinstance(raw_lbl, str):
            is_fake = raw_lbl.strip().lower() in ("fake", "spoof", "ai", "synthetic", "1")
        else:
            is_fake = int(raw_lbl) == 1

        split = _pick_split(rng, val_ratio, test_ratio)
        if is_fake:
            _save_wav(mod_dir, split, "fake", f"mod_f_{fake_cnt:05d}.wav", wav, sr)
            fake_cnt += 1
        else:
            _save_wav(mod_dir, split, "real", f"mod_r_{real_cnt:05d}.wav", wav, sr)
            real_cnt += 1

    assert real_cnt > 0 and fake_cnt > 0, f"modern_tts preparation failed: real={real_cnt}, fake={fake_cnt}"

    with open(marker, "w", encoding="utf-8") as f:
        f.write(f"real={real_cnt},fake={fake_cnt}\n")
    print(f"[Done] modern_tts_suite: real={real_cnt}, fake={fake_cnt} -> {mod_dir}")
    return mod_dir


def main():
    p = argparse.ArgumentParser(description="Prepare Indian & Modern TTS training audio folders")
    p.add_argument("--out_dir", type=str, default="/kaggle/working/modern_data")
    p.add_argument("--indictts_real_cap", type=int, default=2500)
    p.add_argument("--indictts_fake_cap", type=int, default=3500)
    p.add_argument("--indian_cv_real_cap", type=int, default=1000)
    p.add_argument("--val_ratio", type=float, default=0.10)
    p.add_argument("--test_ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    prepare_indictts_and_indian_accent(
        args.out_dir,
        indictts_real_cap=args.indictts_real_cap,
        indictts_fake_cap=args.indictts_fake_cap,
        indian_cv_real_cap=args.indian_cv_real_cap,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    prepare_modern_tts(args.out_dir, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed)


if __name__ == "__main__":
    main()
