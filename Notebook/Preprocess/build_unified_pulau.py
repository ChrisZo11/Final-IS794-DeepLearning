"""
Build Data/Unified_Pulau dataset by physically copying WAV chunks from Data/Unified
and regrouping the 38 Indonesian provinces into 7 island clusters (pulau).

Output format (100% compatible with existing Wav2Vec2 / HuBERT notebooks):
- Data/Unified_Pulau/{train,val,test}/{pulau}/*.wav
- metadata.csv (keeps original `provinsi`, updates `label` and `chunk_path`)
- song_split.csv (keeps original `provinsi`, updates `label`, preserves leakage-free splits)
- class_weights.json (balanced class weights for the 7 island clusters, label_mode="pulau")
- corrupt_files.log
"""

import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "Data" / "Unified"
OUT_DIR = PROJECT_ROOT / "Data" / "Unified_Pulau"

TARGET_SR = 16000

PROVINCE_TO_PULAU = {
    # Sumatera (10)
    "Aceh": "Sumatera",
    "Sumatera_Utara": "Sumatera",
    "Sumatera_Barat": "Sumatera",
    "Riau": "Sumatera",
    "Kepulauan_Riau": "Sumatera",
    "Jambi": "Sumatera",
    "Bengkulu": "Sumatera",
    "Sumatera_Selatan": "Sumatera",
    "Kepulauan_Bangka_Belitung": "Sumatera",
    "Lampung": "Sumatera",
    # Jawa (6)
    "Banten": "Jawa",
    "Jakarta": "Jawa",
    "Jawa_Barat": "Jawa",
    "Jawa_Tengah": "Jawa",
    "Yogyakarta": "Jawa",
    "Jawa_Timur": "Jawa",
    # Kalimantan (5)
    "Kalimantan_Barat": "Kalimantan",
    "Kalimantan_Tengah": "Kalimantan",
    "Kalimantan_Selatan": "Kalimantan",
    "Kalimantan_Timur": "Kalimantan",
    "Kalimantan_Utara": "Kalimantan",
    # Sulawesi (6)
    "Sulawesi_Utara": "Sulawesi",
    "Gorontalo": "Sulawesi",
    "Sulawesi_Tengah": "Sulawesi",
    "Sulawesi_Barat": "Sulawesi",
    "Sulawesi_Selatan": "Sulawesi",
    "Sulawesi_Tenggara": "Sulawesi",
    # Bali & Nusa Tenggara (3)
    "Bali": "Bali_Nusa_Tenggara",
    "Nusa_Tenggara_Barat": "Bali_Nusa_Tenggara",
    "Nusa_Tenggara_Timur": "Bali_Nusa_Tenggara",
    # Maluku (2)
    "Maluku": "Maluku",
    "Maluku_Utara": "Maluku",
    # Papua (6)
    "Papua": "Papua",
    "Papua_Barat": "Papua",
    "Papua_Barat_Daya": "Papua",
    "Papua_Tengah": "Papua",
    "Papua_Pegunungan": "Papua",
    "Papua_Selatan": "Papua",
}


def copy_pair(pair: tuple[Path, Path]) -> None:
    src, dst = pair
    shutil.copy2(src, dst)


def main():
    t0 = time.time()

    df_meta = pd.read_csv(SRC_DIR / "metadata.csv")
    df_split = pd.read_csv(SRC_DIR / "song_split.csv")

    # Validate mapping coverage
    unmapped_meta = set(df_meta["provinsi"].unique()) - set(PROVINCE_TO_PULAU.keys())
    unmapped_split = set(df_split["provinsi"].unique()) - set(PROVINCE_TO_PULAU.keys())
    assert not unmapped_meta, f"Unmapped provinces in metadata.csv: {unmapped_meta}"
    assert not unmapped_split, f"Unmapped provinces in song_split.csv: {unmapped_split}"

    all_clusters = sorted(set(PROVINCE_TO_PULAU.values()))

    # Create output directories
    for split in ("train", "val", "test"):
        for cluster in all_clusters:
            (OUT_DIR / split / cluster).mkdir(parents=True, exist_ok=True)

    # Build copy tasks and updated metadata
    copy_tasks: list[tuple[Path, Path]] = []
    new_chunk_paths: list[str] = []
    new_labels: list[str] = []
    seen_dst: set[Path] = set()

    for row in df_meta.itertuples(index=False):
        cluster = PROVINCE_TO_PULAU[row.provinsi]
        filename = Path(str(row.chunk_path).replace("\\", "/")).name
        src_path = SRC_DIR / row.split / row.provinsi / filename
        dst_path = OUT_DIR / row.split / cluster / filename

        assert dst_path not in seen_dst, f"Duplicate destination filename: {dst_path}"
        seen_dst.add(dst_path)

        copy_tasks.append((src_path, dst_path))
        new_chunk_paths.append(f"Unified_Pulau/{row.split}/{cluster}/{filename}")
        new_labels.append(cluster)

    print(f"Copying {len(copy_tasks):,} WAV files physically from {SRC_DIR} -> {OUT_DIR} ...", flush=True)

    n_workers = min(16, (os.cpu_count() or 4) * 2)
    done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for _ in ex.map(copy_pair, copy_tasks, chunksize=64):
            done += 1
            if done % 10000 == 0 or done == len(copy_tasks):
                elapsed = time.time() - t0
                print(f"  [{done:,}/{len(copy_tasks):,}] elapsed={elapsed:.1f}s", flush=True)

    # Update metadata.csv and song_split.csv
    df_meta_out = df_meta.copy()
    df_meta_out["label"] = new_labels
    df_meta_out["chunk_path"] = new_chunk_paths
    df_meta_out = df_meta_out.sort_values(["split", "label", "provinsi", "song_id", "start_sec"]).reset_index(drop=True)

    df_split_out = df_split.copy()
    df_split_out["label"] = df_split_out["provinsi"].map(PROVINCE_TO_PULAU)
    df_split_out = df_split_out.sort_values(["label", "provinsi", "song_id"]).reset_index(drop=True)

    # Leakage verification
    assert (df_meta_out.groupby("song_id")["split"].nunique() == 1).all(), "Song leakage detected!"
    assert (df_split_out.groupby("song_id")["split"].nunique() == 1).all(), "Song split leakage detected!"

    df_meta_out.to_csv(OUT_DIR / "metadata.csv", index=False)
    df_split_out.to_csv(OUT_DIR / "song_split.csv", index=False)

    # Copy corrupt_files.log if present
    src_corrupt = SRC_DIR / "corrupt_files.log"
    if src_corrupt.exists():
        shutil.copy2(src_corrupt, OUT_DIR / "corrupt_files.log")

    # Compute balanced class weights matching Unified/class_weights.json
    label2id = {c: i for i, c in enumerate(all_clusters)}
    id2label = {str(i): c for i, c in enumerate(all_clusters)}
    train_counts_series = df_meta_out[df_meta_out["split"] == "train"]["label"].value_counts()
    train_chunk_counts = {c: int(train_counts_series.get(c, 0)) for c in all_clusters}
    total_train = sum(train_chunk_counts.values())
    n_classes = len(all_clusters)
    class_weights = {
        c: (float(total_train) / (n_classes * cnt) if cnt > 0 else 0.0)
        for c, cnt in train_chunk_counts.items()
    }
    weights_by_id = [class_weights[c] for c in all_clusters]

    cw_payload = {
        "label_mode": "pulau",
        "sample_rate": TARGET_SR,
        "label2id": label2id,
        "id2label": id2label,
        "train_chunk_counts": train_chunk_counts,
        "class_weights": class_weights,
        "weights_by_id": weights_by_id,
        "province_to_pulau": PROVINCE_TO_PULAU,
    }
    with open(OUT_DIR / "class_weights.json", "w", encoding="utf-8") as f:
        json.dump(cw_payload, f, indent=2)

    # Final disk verification
    actual_wavs = sum(1 for _ in OUT_DIR.rglob("*.wav"))
    assert actual_wavs == len(df_meta_out), f"Mismatch WAV count: disk={actual_wavs}, meta={len(df_meta_out)}"

    elapsed = time.time() - t0
    print(f"\nDONE in {elapsed:.1f}s!")
    print(f"Output directory : {OUT_DIR}")
    print(f"Total songs      : {len(df_split_out):,}")
    print(f"Total WAV chunks : {actual_wavs:,}")
    print("\nSummary per cluster (songs & train chunks):")
    ct_songs = pd.crosstab(df_split_out["label"], df_split_out["split"])
    ct_songs["total_songs"] = ct_songs.sum(axis=1)
    ct_chunks = pd.crosstab(df_meta_out["label"], df_meta_out["split"])
    ct_chunks["total_chunks"] = ct_chunks.sum(axis=1)
    summary = ct_songs[["total_songs", "train", "val", "test"]].join(
        ct_chunks[["total_chunks"]].rename(columns={"total_chunks": "chunks"})
    )
    summary["weight"] = [round(class_weights[c], 4) for c in summary.index]
    print(summary.to_string())


if __name__ == "__main__":
    main()
