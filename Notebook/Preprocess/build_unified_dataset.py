"""
Build Data/Unified dataset (Option 1: clean re-chunk from raw audio).

- Sources:
  - All 1,220 cleaned songs & leakage-free splits from Data/New_Data/processed_dataset_baru/song_split.csv
  - Plus the 1 unique song from Old_Data not present in New_Data:
    Nusa_Tenggara_Timur__809_We_Oe_Excerpt (assigned to train)
- Output format (100% compatible with existing Wav2Vec2 / HuBERT notebooks):
  - 16,000 Hz mono 16-bit PCM WAV, 5.0 s (80,000 samples)
  - Song-level peak normalization to 0.95
  - Sliding window hop 2.5 s (50% overlap), silent chunks dropped (RMS < 0.005)
  - Evenly spaced cap: max 60 chunks/song (train), max 20 chunks/song (val/test)
  - Generates metadata.csv, song_split.csv, class_weights.json, _manifest/*.json, corrupt_files.log
"""

import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
NEW_DATA_ROOT = PROJECT_ROOT / "Data" / "New_Data"
NEW_SPLIT_CSV = NEW_DATA_ROOT / "processed_dataset_baru" / "song_split.csv"
OLD_EXTRA_SONG = {
    "song_id": "Nusa_Tenggara_Timur__809_We_Oe_Excerpt",
    "original_file": "Data/Old_Data/data/Nusa_Tenggara_Timur/809_We_Oe_Excerpt.m4a",
    "provinsi": "Nusa_Tenggara_Timur",
    "label": "Nusa_Tenggara_Timur",
    "split": "train",
    "abs_path": str(PROJECT_ROOT / "Data" / "Old_Data" / "data" / "Nusa_Tenggara_Timur" / "809_We_Oe_Excerpt.m4a"),
}
OUT_DIR = PROJECT_ROOT / "Data" / "Unified"

# Audio & chunking config
TARGET_SR = 16000
CHUNK_SEC = 5.0
HOP_SEC = 2.5
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_SEC)   # 80,000
HOP_SAMPLES = int(TARGET_SR * HOP_SEC)       # 40,000
SILENCE_RMS_THRESH = 0.005
PEAK_TARGET = 0.95
MAX_CHUNKS_BY_SPLIT = {
    "train": 60,
    "val": 20,
    "test": 20,
}


def decode_audio_ffmpeg(file_path: str, sr: int = TARGET_SR) -> np.ndarray:
    """Decode any audio file to mono float32 numpy array at target sample rate via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-i", file_path,
        "-ac", "1",
        "-ar", str(sr),
        "-f", "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or len(proc.stdout) == 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return audio


def process_one_song(task: dict) -> dict:
    song_id = task["song_id"]
    orig_file = task["original_file"]
    provinsi = task["provinsi"]
    label = task["label"]
    split = task["split"]
    abs_path = task["abs_path"]

    try:
        audio = decode_audio_ffmpeg(abs_path, TARGET_SR)
        if len(audio) == 0:
            raise RuntimeError("Decoded audio has 0 samples")

        duration_sec = len(audio) / TARGET_SR

        # Song-level peak normalization
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            audio = audio * (PEAK_TARGET / peak)

        # Generate candidate sliding-window chunks
        candidates = []
        if len(audio) < CHUNK_SAMPLES:
            padded_chunk = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
            padded_chunk[:len(audio)] = audio
            rms = float(np.sqrt(np.mean(padded_chunk ** 2)))
            candidates.append((0.0, padded_chunk, True, rms))
        else:
            start = 0
            while start + CHUNK_SAMPLES <= len(audio):
                seg = audio[start:start + CHUNK_SAMPLES]
                rms = float(np.sqrt(np.mean(seg ** 2)))
                candidates.append((start / TARGET_SR, seg, False, rms))
                start += HOP_SAMPLES
            # Tail chunk if significant remainder (>= 1.0s)
            if start < len(audio) and (len(audio) - start) >= TARGET_SR:
                padded_chunk = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
                rem = audio[start:]
                padded_chunk[:len(rem)] = rem
                rms = float(np.sqrt(np.mean(padded_chunk ** 2)))
                candidates.append((start / TARGET_SR, padded_chunk, True, rms))

        # Filter silent chunks (keep loudest if all silent)
        non_silent = [c for c in candidates if c[3] >= SILENCE_RMS_THRESH]
        n_silent_dropped = len(candidates) - len(non_silent)
        if not non_silent:
            non_silent = [max(candidates, key=lambda c: c[3])]
            n_silent_dropped = len(candidates) - 1

        # Evenly spaced cap per split
        max_chunks = MAX_CHUNKS_BY_SPLIT[split]
        if len(non_silent) > max_chunks:
            indices = np.linspace(0, len(non_silent) - 1, max_chunks, dtype=int)
            selected = [non_silent[i] for i in indices]
        else:
            selected = non_silent

        # Write WAV files
        dest_dir = OUT_DIR / split / provinsi
        dest_dir.mkdir(parents=True, exist_ok=True)

        chunk_records = []
        for idx, (start_sec, seg, is_padded, _rms) in enumerate(selected):
            fname = f"{song_id}__{idx:04d}.wav"
            out_wav = dest_dir / fname
            sf.write(str(out_wav), np.clip(seg, -1.0, 1.0), TARGET_SR, subtype="PCM_16")
            rel_chunk_path = f"Unified/{split}/{provinsi}/{fname}"
            chunk_records.append({
                "chunk_path": rel_chunk_path,
                "song_id": song_id,
                "original_file": orig_file,
                "provinsi": provinsi,
                "label": label,
                "split": split,
                "start_sec": round(float(start_sec), 3),
                "padded": bool(is_padded),
            })

        # Write per-song manifest
        manifest_dir = OUT_DIR / "_manifest"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "song_id": song_id,
            "duration_sec": duration_sec,
            "n_silent_dropped": n_silent_dropped,
            "chunks": chunk_records,
        }
        with open(manifest_dir / f"{song_id}.json", "w", encoding="utf-8") as mf:
            json.dump(manifest, mf)

        return {"ok": True, "song_id": song_id, "chunks": chunk_records, "task": task}
    except Exception as e:
        return {"ok": False, "song_id": song_id, "error": str(e), "task": task}


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_new = pd.read_csv(NEW_SPLIT_CSV)
    tasks = []
    for _, row in df_new.iterrows():
        abs_path = str(NEW_DATA_ROOT / row["original_file"])
        tasks.append({
            "song_id": row["song_id"],
            "original_file": row["original_file"],
            "provinsi": row["provinsi"],
            "label": row["label"],
            "split": row["split"],
            "abs_path": abs_path,
        })

    # Add the 1 unique song from Old_Data if present on disk
    if os.path.exists(OLD_EXTRA_SONG["abs_path"]):
        tasks.append(OLD_EXTRA_SONG)

    all_provinces = sorted({t["provinsi"] for t in tasks})
    for split in ("train", "val", "test"):
        for prov in all_provinces:
            (OUT_DIR / split / prov).mkdir(parents=True, exist_ok=True)

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Processing {len(tasks)} songs with {n_workers} workers -> {OUT_DIR}")

    all_chunks = []
    ok_songs = []
    corrupt_logs = []

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = [ex.submit(process_one_song, t) for t in tasks]
        done_cnt = 0
        for fut in as_completed(futures):
            res = fut.result()
            done_cnt += 1
            if res["ok"]:
                all_chunks.extend(res["chunks"])
                t = res["task"]
                ok_songs.append({
                    "song_id": t["song_id"],
                    "original_file": t["original_file"],
                    "provinsi": t["provinsi"],
                    "label": t["label"],
                    "split": t["split"],
                })
            else:
                corrupt_logs.append(f"{res['song_id']}\t{res['task']['abs_path']}\t{res['error']}")
            if done_cnt % 200 == 0 or done_cnt == len(tasks):
                elapsed = time.time() - t0
                print(f"  [{done_cnt}/{len(tasks)}] chunks={len(all_chunks)} corrupt={len(corrupt_logs)} elapsed={elapsed:.1f}s", flush=True)

    # Sort deterministically
    df_meta = pd.DataFrame(all_chunks).sort_values(["split", "provinsi", "song_id", "start_sec"]).reset_index(drop=True)
    df_split = pd.DataFrame(ok_songs).sort_values(["provinsi", "song_id"]).reset_index(drop=True)

    df_meta.to_csv(OUT_DIR / "metadata.csv", index=False)
    df_split.to_csv(OUT_DIR / "song_split.csv", index=False)

    with open(OUT_DIR / "corrupt_files.log", "w", encoding="utf-8") as cf:
        cf.write("\n".join(corrupt_logs))

    # Build class_weights.json (balanced formula matching existing notebooks)
    label2id = {p: i for i, p in enumerate(all_provinces)}
    id2label = {str(i): p for i, p in enumerate(all_provinces)}
    train_counts_series = df_meta[df_meta["split"] == "train"]["label"].value_counts()
    train_chunk_counts = {p: int(train_counts_series.get(p, 0)) for p in all_provinces}
    total_train = sum(train_chunk_counts.values())
    n_classes = len(all_provinces)
    class_weights = {
        p: (float(total_train) / (n_classes * cnt) if cnt > 0 else 0.0)
        for p, cnt in train_chunk_counts.items()
    }
    weights_by_id = [class_weights[p] for p in all_provinces]

    cw_payload = {
        "label_mode": "provinsi",
        "sample_rate": TARGET_SR,
        "label2id": label2id,
        "id2label": id2label,
        "train_chunk_counts": train_chunk_counts,
        "class_weights": class_weights,
        "weights_by_id": weights_by_id,
    }
    with open(OUT_DIR / "class_weights.json", "w", encoding="utf-8") as cwf:
        json.dump(cw_payload, cwf, indent=2)

    elapsed = time.time() - t0
    print(f"\nDONE in {elapsed:.1f}s!")
    print(f"Songs processed: {len(df_split)} (corrupt: {len(corrupt_logs)})")
    print(f"Total chunks: {len(df_meta)}")
    print(df_meta["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
