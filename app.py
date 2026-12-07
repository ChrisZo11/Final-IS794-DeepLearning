import io
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
import torch
import torch.nn as nn
from scipy.signal import resample_poly
from transformers import AutoModel

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Klasifikasi Musik Tradisional Indonesia — HuBERT & Wav2Vec 2.0",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Read before the sidebar toggle renders: Streamlit stores the clicked value in session_state before the rerun.
DARK_MODE = st.session_state.get("dark_mode", False)

THEMES = {
    False: {
        "bg": "#FFFFFF", "bg2": "#F8FAFC", "text": "#0F172A", "sub": "#334155",
        "muted": "#64748B", "border": "#E2E8F0", "grid": "#CBD5E1", "accent": "#1E40AF",
    },
    True: {
        "bg": "#0F172A", "bg2": "#1E293B", "text": "#E2E8F0", "sub": "#CBD5E1",
        "muted": "#94A3B8", "border": "#334155", "grid": "#475569", "accent": "#60A5FA",
    },
}
T = THEMES[DARK_MODE]

st.markdown(
    f"""
    <style>
    .block-container {{ padding-top: 1.8rem; padding-bottom: 2.5rem; }}
    .pred-card {{
        background: {T["bg2"]};
        border: 1px solid {T["border"]};
        border-left: 5px solid {T["accent"]};
        border-radius: 8px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }}
    .pred-label {{
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {T["muted"]};
        margin-bottom: 0.2rem;
    }}
    .pred-value {{
        font-size: 1.65rem;
        font-weight: 700;
        color: {T["text"]};
        margin-bottom: 0.2rem;
    }}
    .pred-sub {{
        font-size: 0.92rem;
        color: {T["sub"]};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

if DARK_MODE:
    # Streamlit has no API to switch the theme at runtime, so dark mode overrides the light theme with CSS.
    st.markdown(
        f"""
        <style>
        .stApp, [data-testid="stHeader"] {{ background-color: {T["bg"]}; color: {T["text"]}; }}
        [data-testid="stSidebar"], [data-testid="stSidebarContent"] {{ background-color: {T["bg2"]}; }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
        .stApp p, .stApp li, .stApp label, .stApp summary, .stApp strong,
        [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"],
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{ color: {T["text"]}; }}
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
        [data-testid="stFileUploaderDropzone"] small {{ color: {T["muted"]}; }}
        .stApp code {{ background-color: {T["bg2"]}; color: {T["accent"]}; }}
        .stApp hr {{ border-color: {T["border"]}; }}
        [data-testid="stHeader"] button, [data-testid="stHeader"] svg,
        [data-testid="stSidebar"] button svg {{ color: {T["text"]}; fill: currentColor; }}
        .stSelectbox .react-aria-ComboBox > div, [data-baseweb="select"] > div,
        [data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] details {{
            background-color: {T["bg2"]}; border-color: {T["border"]}; color: {T["text"]};
        }}
        .stSelectbox input {{ color: {T["text"]}; }}
        .stSelectbox svg, [data-testid="stFileUploaderDropzone"] span {{ color: {T["muted"]}; }}
        [data-testid="stSelectboxVirtualDropdown"] {{ background-color: {T["bg2"]}; }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"] {{ color: {T["text"]}; }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {{
            background-color: {T["border"]};
        }}
        .stApp {{ color-scheme: dark; }}
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary:hover {{
            background-color: {T["bg2"]}; color: {T["text"]};
        }}
        /* st.dataframe is drawn on a canvas that ignores CSS colors, so invert it instead. */
        [data-testid="stDataFrame"] {{ filter: invert(0.92) hue-rotate(180deg); }}
        [data-testid="stCheckbox"] label:has(input:not(:checked)) > div:first-of-type,
        [data-testid="stRadioOption"]:has(input:not(:checked)) > div > div,
        [data-testid="stRadioOption"]:has(input:not(:checked)) > div > div > div {{
            background-color: {T["bg2"]}; border-color: {T["muted"]};
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            background-color: {T["bg"]}; color: {T["text"]}; border-color: {T["border"]};
        }}
        [data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] {{
            background-color: {T["bg2"]}; color: {T["text"]};
        }}
        [data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] {{
            background-color: {T["border"]};
        }}
        [data-baseweb="tab-list"] {{ border-color: {T["border"]}; }}
        [data-baseweb="tab"] p {{ color: {T["muted"]}; }}
        [data-baseweb="tab"][aria-selected="true"] p {{ color: {T["text"]}; }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
TARGET_SR = 16000
CHUNK_SEC = 5.0
HOP_SEC = 2.5
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_SEC)   # 80,000
HOP_SAMPLES = int(TARGET_SR * HOP_SEC)       # 40,000
SILENCE_RMS_THRESH = 0.005
PEAK_TARGET = 0.95
MAX_INFER_CHUNKS = 20
NUM_LAYERS = 13
EMBED_DIM = 768

MODEL_OPTIONS = {
    "HuBERT-Base (Tuned — Terbaik)": {
        "key": "hubert_base",
        "hf_name": "facebook/hubert-base-ls960",
    },
    "Wav2Vec 2.0-Base (Tuned)": {
        "key": "wav2vec2_base",
        "hf_name": "facebook/wav2vec2-base",
    },
}

SCENARIO_OPTIONS = {
    "7 Klaster Wilayah Pulau (Rekomendasi)": {
        "suffix": "unified_pulau",
        "cw_path": PROJECT_ROOT / "Data" / "Unified_Pulau" / "class_weights.json",
        "desc": "Mengelompokkan lagu ke 7 klaster kepulauan utama Nusantara (Akurasi Uji hingga 54,84%).",
    },
    "38 Provinsi Indonesia (Detail)": {
        "suffix": "unified",
        "cw_path": PROJECT_ROOT / "Data" / "Unified" / "class_weights.json",
        "desc": "Mengklasifikasikan lagu secara spesifik ke salah satu dari 38 provinsi di Indonesia (Akurasi Uji hingga 38,17%).",
    },
}


# ---------------------------------------------------------------------------
# Probe Architecture (Identical to Training Notebooks)
# ---------------------------------------------------------------------------
class TunedProbe(nn.Module):
    def __init__(
        self,
        num_layers: int,
        embed_dim: int,
        num_classes: int,
        hidden_dim: int = 512,
        num_mlp_layers: int = 1,
        dropout: float = 0.2,
        use_layernorm: bool = False,
    ):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        layers: list[nn.Module] = []
        in_dim = embed_dim
        if use_layernorm:
            layers.append(nn.LayerNorm(in_dim))
        for _ in range(num_mlp_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            if use_layernorm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.layer_weights, dim=0).view(1, -1, 1)
        agg = (x * w).sum(dim=1)
        return self.head(agg)


# ---------------------------------------------------------------------------
# Cached Model Loaders (Memory-Safe for Streamlit Cloud 1 GB RAM)
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(max_entries=1, show_spinner=False)
def load_backbone(hf_name: str):
    device = get_device()
    backbone = AutoModel.from_pretrained(hf_name)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone.to(device)


@st.cache_data(show_spinner=False)
def load_label_metadata(cw_path_str: str) -> dict:
    with open(cw_path_str, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_pulau_mapping() -> dict[str, str]:
    pulau_cw = PROJECT_ROOT / "Data" / "Unified_Pulau" / "class_weights.json"
    if pulau_cw.exists():
        with open(pulau_cw, encoding="utf-8") as f:
            return json.load(f).get("province_to_pulau", {})
    return {}


@st.cache_resource(max_entries=4, show_spinner=False)
def load_probe(run_dir_str: str, num_classes: int):
    run_dir = Path(run_dir_str)
    with open(run_dir / "best_hparams.json", encoding="utf-8") as f:
        hp = json.load(f)["params"]

    probe = TunedProbe(
        num_layers=NUM_LAYERS,
        embed_dim=EMBED_DIM,
        num_classes=num_classes,
        hidden_dim=int(hp["hidden_dim"]),
        num_mlp_layers=int(hp["num_mlp_layers"]),
        dropout=float(hp["dropout"]),
        use_layernorm=bool(hp["use_layernorm"]),
    )
    device = get_device()
    state_dict = torch.load(
        run_dir / "best_tuned_probe.pt",
        map_location=device,
        weights_only=True,
    )
    probe.load_state_dict(state_dict)
    probe.eval()
    return probe.to(device)


# ---------------------------------------------------------------------------
# Audio Decoding & Preprocessing Pipeline
# ---------------------------------------------------------------------------
# Approximate (lat, lon) per label: island-cluster centroids and provincial capitals.
REGION_COORDS = {
    "Sumatera": (-0.5, 101.5), "Jawa": (-7.3, 110.0), "Kalimantan": (0.5, 114.0),
    "Sulawesi": (-2.0, 120.5), "Bali_Nusa_Tenggara": (-8.6, 118.0), "Maluku": (-3.2, 129.0),
    "Papua": (-4.0, 138.0),
    "Aceh": (4.7, 96.75), "Bali": (-8.4, 115.2), "Banten": (-6.4, 106.1), "Bengkulu": (-3.8, 102.3),
    "Gorontalo": (0.6, 122.4), "Jakarta": (-6.2, 106.85), "Jambi": (-1.6, 103.6),
    "Jawa_Barat": (-6.9, 107.6), "Jawa_Tengah": (-7.15, 110.1), "Jawa_Timur": (-7.5, 112.5),
    "Kalimantan_Barat": (-0.1, 111.1), "Kalimantan_Selatan": (-3.1, 115.3),
    "Kalimantan_Tengah": (-1.7, 113.4), "Kalimantan_Timur": (0.5, 116.4), "Kalimantan_Utara": (3.0, 116.0),
    "Kepulauan_Bangka_Belitung": (-2.7, 106.4), "Kepulauan_Riau": (1.0, 104.5), "Lampung": (-4.6, 105.4),
    "Maluku_Utara": (1.6, 127.8), "Nusa_Tenggara_Barat": (-8.65, 117.4),
    "Nusa_Tenggara_Timur": (-8.65, 121.1), "Papua_Barat": (-1.3, 133.2), "Papua_Barat_Daya": (-1.0, 131.5),
    "Papua_Pegunungan": (-4.1, 138.9), "Papua_Selatan": (-7.0, 139.8), "Papua_Tengah": (-3.6, 136.1),
    "Riau": (0.3, 101.7), "Sulawesi_Barat": (-2.8, 119.2), "Sulawesi_Selatan": (-3.7, 120.0),
    "Sulawesi_Tengah": (-1.4, 121.4), "Sulawesi_Tenggara": (-4.1, 122.2), "Sulawesi_Utara": (1.0, 124.6),
    "Sumatera_Barat": (-0.7, 100.8), "Sumatera_Selatan": (-3.3, 104.0), "Sumatera_Utara": (2.1, 99.5),
    "Yogyakarta": (-7.8, 110.4),
}
# Province-level "Papua"/"Maluku" share names with clusters; their provincial capitals:
PROVINCE_COORDS_OVERRIDE = {"Papua": (-2.5, 140.7), "Maluku": (-3.7, 128.2)}


def format_label(name: str) -> str:
    return name.replace("_", " ")


def decode_audio_bytes(raw_bytes: bytes, suffix: str = ".wav") -> np.ndarray:
    """Decode uploaded audio bytes to 16 kHz mono float32 numpy array."""
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != TARGET_SR:
            g = math.gcd(int(sr), TARGET_SR)
            wav = resample_poly(wav, TARGET_SR // g, int(sr) // g).astype(np.float32)
        return wav.astype(np.float32)
    except Exception:
        pass

    # Fallback via ffmpeg for compressed containers (.mp3, .m4a, .aac, .ogg)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        cmd = [
            "ffmpeg",
            "-v", "error",
            "-i", tmp_path,
            "-ac", "1",
            "-ar", str(TARGET_SR),
            "-f", "f32le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0 or len(proc.stdout) == 0:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"Gagal membaca file audio via ffmpeg: {err}")
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def build_inference_chunks(
    audio: np.ndarray,
    apply_peak_norm: bool = True,
    max_chunks: int = MAX_INFER_CHUNKS,
) -> tuple[np.ndarray, list[dict], int]:
    """
    Replicate the exact Unified preprocessing protocol:
    - Optional song-level peak normalization to 0.95
    - 5.0s sliding window with 2.5s hop (50% overlap)
    - Drop silent chunks (RMS < 0.005), keeping loudest if all silent
    - Evenly spaced cap up to max_chunks (default 20, matching test split)
    """
    proc_audio = audio.astype(np.float32).copy()
    if apply_peak_norm:
        peak = float(np.max(np.abs(proc_audio)))
        if peak > 1e-6:
            proc_audio = proc_audio * (PEAK_TARGET / peak)

    candidates = []
    if len(proc_audio) < CHUNK_SAMPLES:
        padded = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        padded[: len(proc_audio)] = proc_audio
        rms = float(np.sqrt(np.mean(padded ** 2)))
        candidates.append({"start_sec": 0.0, "end_sec": len(proc_audio) / TARGET_SR, "wav": padded, "rms": rms, "padded": True})
    else:
        start = 0
        while start + CHUNK_SAMPLES <= len(proc_audio):
            seg = proc_audio[start : start + CHUNK_SAMPLES]
            rms = float(np.sqrt(np.mean(seg ** 2)))
            candidates.append({
                "start_sec": start / TARGET_SR,
                "end_sec": (start + CHUNK_SAMPLES) / TARGET_SR,
                "wav": seg,
                "rms": rms,
                "padded": False,
            })
            start += HOP_SAMPLES

        if start < len(proc_audio) and (len(proc_audio) - start) >= TARGET_SR:
            padded = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
            rem = proc_audio[start:]
            padded[: len(rem)] = rem
            rms = float(np.sqrt(np.mean(padded ** 2)))
            candidates.append({
                "start_sec": start / TARGET_SR,
                "end_sec": len(proc_audio) / TARGET_SR,
                "wav": padded,
                "rms": rms,
                "padded": True,
            })

    non_silent = [c for c in candidates if c["rms"] >= SILENCE_RMS_THRESH]
    n_silent_dropped = len(candidates) - len(non_silent)
    if not non_silent:
        non_silent = [max(candidates, key=lambda c: c["rms"])]
        n_silent_dropped = len(candidates) - 1

    if len(non_silent) > max_chunks:
        indices = np.linspace(0, len(non_silent) - 1, max_chunks, dtype=int)
        selected = [non_silent[i] for i in indices]
    else:
        selected = non_silent

    return proc_audio, selected, n_silent_dropped


@torch.no_grad()
def predict_chunks(
    chunks: list[dict],
    backbone: nn.Module,
    probe: nn.Module,
    progress_bar=None,
    batch_size: int = 8,
) -> np.ndarray:
    """Run frozen SSL backbone + TunedProbe on 5s chunks, returning (N_chunks, N_classes) probabilities."""
    device = get_device()
    wav_stack = np.stack([c["wav"] for c in chunks], axis=0)
    all_probs = []
    total = len(wav_stack)

    for start_idx in range(0, total, batch_size):
        end_idx = min(start_idx + batch_size, total)
        batch_wav = torch.from_numpy(wav_stack[start_idx:end_idx]).to(device)
        out = backbone(batch_wav, output_hidden_states=True)
        # Stack (L, B, T, D) -> mean over T -> permute to (B, L, D)
        hs = torch.stack(out.hidden_states, dim=0).mean(dim=2).permute(1, 0, 2).float()
        logits = probe(hs)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        if progress_bar is not None:
            progress_bar.progress(end_idx / total, text=f"Mengekstraksi representasi audio ({end_idx}/{total} segmen)...")

    return np.concatenate(all_probs, axis=0)


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------
def plot_style():
    """Matplotlib colors that follow the active light/dark theme."""
    return plt.rc_context({
        "figure.facecolor": T["bg"],
        "axes.facecolor": T["bg"],
        "savefig.facecolor": T["bg"],
        "text.color": T["text"],
        "axes.labelcolor": T["text"],
        "axes.titlecolor": T["text"],
        "axes.edgecolor": T["border"],
        "xtick.color": T["muted"],
        "ytick.color": T["muted"],
        "grid.color": T["grid"],
        "legend.facecolor": T["bg2"],
        "legend.edgecolor": T["border"],
        "legend.labelcolor": T["text"],
    })


def plot_waveform_and_spectrogram(audio: np.ndarray, chunks: list[dict]) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 4.4), dpi=140, gridspec_kw={"height_ratios": [1, 1.25]})

    # Waveform (downsample for fast plotting on long songs)
    step = max(1, len(audio) // 12000)
    t = np.arange(0, len(audio), step) / TARGET_SR
    axes[0].plot(t, audio[::step], color=T["accent"], linewidth=0.65, alpha=0.88)
    for c in chunks:
        axes[0].axvspan(c["start_sec"], c["end_sec"], color="#0D9488", alpha=0.08)
    axes[0].set_xlim(0, max(len(audio) / TARGET_SR, 0.1))
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].set_ylabel("Amplitudo", fontsize=8.5)
    axes[0].set_title("Gelombang Audio (16 kHz Mono) & Area Segmen Aktif", fontsize=9.5, fontweight="bold", loc="left")
    axes[0].grid(alpha=0.25, linestyle="--")

    # Spectrogram (first 60s max for visual clarity)
    max_spec_samples = min(len(audio), TARGET_SR * 60)
    axes[1].specgram(
        audio[:max_spec_samples] + 1e-8,
        NFFT=512,
        Fs=TARGET_SR,
        noverlap=256,
        cmap="magma",
    )
    dur_note = " (60 detik pertama)" if len(audio) > max_spec_samples else ""
    axes[1].set_title(f"Spektrogram Frekuensi (0–8 kHz){dur_note}", fontsize=9.5, fontweight="bold", loc="left")
    axes[1].set_xlabel("Waktu (detik)", fontsize=8.5)
    axes[1].set_ylabel("Frekuensi (Hz)", fontsize=8.5)

    plt.tight_layout()
    return fig


def plot_probability_bars(df_probs: pd.DataFrame, top_k: int) -> plt.Figure:
    sub = df_probs.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, max(3.2, 0.42 * len(sub) + 0.9)), dpi=140)

    colors = ["#94A3B8"] * (len(sub) - 1) + [T["accent"]]
    bars = ax.barh(sub["Wilayah"], sub["Probabilitas (%)"], color=colors, height=0.62)
    ax.set_xlim(0, max(100.0, float(sub["Probabilitas (%)"].max()) * 1.18))
    ax.set_xlabel("Probabilitas Tingkat Lagu (%)", fontsize=9)
    ax.set_title(f"Top-{len(sub)} Distribusi Probabilitas Wilayah", fontsize=10, fontweight="bold", loc="left")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=8.5, color=T["text"])

    plt.tight_layout()
    return fig


def plot_chunk_timeline(chunk_probs: np.ndarray, chunks: list[dict], class_names: list[str], top_indices: list[int]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=140)

    x_sec = [c["start_sec"] for c in chunks]
    palette = [T["accent"], "#0D9488", "#D97706", "#94A3B8" if DARK_MODE else "#64748B"]
    for rank, cls_idx in enumerate(top_indices[:4]):
        ax.plot(
            x_sec,
            chunk_probs[:, cls_idx] * 100.0,
            marker="o",
            markersize=4,
            linewidth=1.7 if rank == 0 else 1.2,
            color=palette[rank % len(palette)],
            label=format_label(class_names[cls_idx]),
        )

    ax.set_title("Dinamika Probabilitas per Segmen 5 Detik", fontsize=10, fontweight="bold", loc="left")
    ax.set_xlabel("Waktu Mulai Segmen (detik)", fontsize=9)
    ax.set_ylabel("Probabilitas Segmen (%)", fontsize=9)
    ax.grid(linestyle="--", alpha=0.3)
    ax.legend(fontsize=8, loc="best", frameon=True)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.toggle("Mode Gelap", key="dark_mode")
    st.markdown("### Konfigurasi Model")
    selected_scenario_label = st.radio(
        "Tingkat Klasifikasi",
        options=list(SCENARIO_OPTIONS.keys()),
        index=0,
    )
    scenario_cfg = SCENARIO_OPTIONS[selected_scenario_label]
    st.caption(scenario_cfg["desc"])

    selected_model_label = st.selectbox(
        "Arsitektur Backbone SSL",
        options=list(MODEL_OPTIONS.keys()),
        index=0,
    )
    model_cfg = MODEL_OPTIONS[selected_model_label]

    run_folder_name = f"{model_cfg['key']}_{scenario_cfg['suffix']}"
    active_run_dir = PROJECT_ROOT / "outputs" / "hparam_tuning" / run_folder_name

    if (active_run_dir / "test_summary.json").exists():
        with open(active_run_dir / "test_summary.json", encoding="utf-8") as f:
            active_summary = json.load(f)
        st.markdown("---")
        st.markdown("**Performa Data Uji (186 Lagu)**")
        c1, c2 = st.columns(2)
        c1.metric("Song Acc", f"{active_summary['test_song_acc'] * 100:.2f}%")
        c2.metric("Macro-F1", f"{active_summary['test_song_f1'] * 100:.2f}%")
        st.caption(f"Backbone: `{model_cfg['hf_name']}`")

    st.markdown("---")
    st.markdown(
        "**IS794 — Deep Learning (Group 06)**  \n"
        "Christian Zoe Beru Tena  \n"
        "Kelvin Alexander  \n"
        "Alfonsus Ronaldy Hidayat"
    )

# ---------------------------------------------------------------------------
# Header & Main Tabs
# ---------------------------------------------------------------------------
st.title("Klasifikasi Musik Tradisional Indonesia")
st.markdown(
    "Sistem identifikasi asal daerah rekaman musik tradisional Nusantara berbasis "
    "*Self-Supervised Audio Foundation Models* (**HuBERT** & **Wav2Vec 2.0**) dengan agregasi tingkat lagu."
)

tab_demo, tab_eval, tab_about = st.tabs([
    "Prediksi Audio",
    "Evaluasi & Perbandingan Model",
    "Metodologi & Informasi Dataset",
])

# ===========================================================================
# TAB 1: LIVE AUDIO PREDICTION
# ===========================================================================
with tab_demo:
    input_mode = st.radio(
        "Sumber Rekaman Audio",
        options=["Unggah File Audio Sendiri", "Gunakan Sampel Lagu Uji (Test Set)"],
        horizontal=True,
    )

    audio_bytes: bytes | None = None
    audio_suffix = ".wav"
    ground_truth_info: dict | None = None
    default_peak_norm = True

    if input_mode == "Unggah File Audio Sendiri":
        uploaded = st.file_uploader(
            "Pilih rekaman lagu daerah (.wav, .mp3, .m4a, .flac, .ogg)",
            type=["wav", "mp3", "m4a", "flac", "ogg"],
        )
        if uploaded is not None:
            audio_bytes = uploaded.getvalue()
            audio_suffix = Path(uploaded.name).suffix.lower() or ".wav"
            default_peak_norm = True
    else:
        manifest_path = PROJECT_ROOT / "assets" / "sample_audio" / "manifest.json"
        if manifest_path.exists():
            with open(manifest_path, encoding="utf-8") as f:
                samples = json.load(f)
            sample_labels = [
                f"{format_label(s['cluster'])} — {format_label(s['provinsi'])} ({s['song_id'].split('__', 1)[-1].replace('_', ' ')})"
                for s in samples
            ]
            chosen_idx = st.selectbox("Pilih sampel potongan lagu dari data uji (belum pernah dilihat saat training):", range(len(samples)), format_func=lambda i: sample_labels[i])
            chosen_sample = samples[chosen_idx]
            sample_file = PROJECT_ROOT / chosen_sample["file"]
            if sample_file.exists():
                audio_bytes = sample_file.read_bytes()
                audio_suffix = ".wav"
                ground_truth_info = chosen_sample
                default_peak_norm = False
        else:
            st.warning("Folder sampel `assets/sample_audio` tidak ditemukan. Silakan unggah file audio secara langsung.")

    if audio_bytes is not None:
        col_player, col_opts = st.columns([2.2, 1.2])
        with col_player:
            st.audio(audio_bytes)
            if ground_truth_info is not None:
                st.caption(
                    f"Label asli sampel uji — Klaster: **{format_label(ground_truth_info['cluster'])}** | "
                    f"Provinsi: **{format_label(ground_truth_info['provinsi'])}** | "
                    f"Mulai pada detik ke-{ground_truth_info['start_sec']:.1f}"
                )
        with col_opts:
            use_peak_norm = st.checkbox(
                "Normalisasi puncak amplitudo (0.95)",
                value=default_peak_norm,
                help="Sesuai protokol pra-pemrosesan lagu utuh pada dataset Unified.",
            )
            run_btn = st.button("Jalankan Klasifikasi Wilayah", type="primary", use_container_width=True)

        if run_btn:
            try:
                with st.spinner("Membaca dan memotong segmen audio (16 kHz mono, jendela 5 detik)..."):
                    raw_audio = decode_audio_bytes(audio_bytes, suffix=audio_suffix)
                    proc_audio, chunks, n_silent_dropped = build_inference_chunks(
                        raw_audio,
                        apply_peak_norm=use_peak_norm,
                        max_chunks=MAX_INFER_CHUNKS,
                    )

                cw_meta = load_label_metadata(str(scenario_cfg["cw_path"]))
                id2label = {int(k): v for k, v in cw_meta["id2label"].items()}
                num_classes = len(id2label)
                class_names = [id2label[i] for i in range(num_classes)]
                prov_to_pulau = load_pulau_mapping()

                with st.spinner(f"Memuat model `{model_cfg['hf_name']}` dan bobot probe..."):
                    backbone = load_backbone(model_cfg["hf_name"])
                    probe = load_probe(str(active_run_dir), num_classes=num_classes)

                prog = st.progress(0.0, text="Menjalankan inferensi segmen...")
                chunk_probs = predict_chunks(chunks, backbone, probe, progress_bar=prog)
                prog.empty()

                # Song-level mean probability pooling
                song_probs = chunk_probs.mean(axis=0)
                sorted_indices = np.argsort(song_probs)[::-1]
                top_idx = int(sorted_indices[0])
                top_label = format_label(class_names[top_idx])
                top_conf = float(song_probs[top_idx] * 100.0)

                sub_region_note = ""
                if scenario_cfg["suffix"] == "unified":
                    mapped_cluster = prov_to_pulau.get(class_names[top_idx], "")
                    if mapped_cluster:
                        sub_region_note = f"Klaster Kepulauan: <b>{format_label(mapped_cluster)}</b> &nbsp;|&nbsp; "

                top3_str = ", ".join(
                    f"{format_label(class_names[int(i)])} ({song_probs[int(i)] * 100:.1f}%)"
                    for i in sorted_indices[:3]
                )

                st.markdown(
                    f"""
                    <div class="pred-card">
                        <div class="pred-label">Prediksi Tingkat Lagu ({selected_model_label})</div>
                        <div class="pred-value">{top_label} — {top_conf:.2f}%</div>
                        <div class="pred-sub">
                            {sub_region_note}Top-3 Kandidat: {top3_str}<br/>
                            Durasi dianalisis: <b>{len(raw_audio) / TARGET_SR:.1f} detik</b> &nbsp;|&nbsp;
                            Segmen aktif (5s): <b>{len(chunks)} segmen</b> (segmen hening dilewati: {n_silent_dropped})
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Build probability table
                rows = []
                for rank_idx in sorted_indices:
                    cname = class_names[int(rank_idx)]
                    row = {
                        "Wilayah": format_label(cname),
                        "Probabilitas (%)": round(float(song_probs[int(rank_idx)] * 100.0), 2),
                    }
                    if scenario_cfg["suffix"] == "unified":
                        row["Klaster Pulau"] = format_label(prov_to_pulau.get(cname, "-"))
                    rows.append(row)
                df_probs = pd.DataFrame(rows)

                col_left, col_right = st.columns([1.15, 1.0])
                with col_left:
                    top_k_bar = 7 if num_classes == 7 else 10
                    with plot_style():
                        fig_bar = plot_probability_bars(df_probs, top_k=top_k_bar)
                    st.pyplot(fig_bar, use_container_width=True)
                    plt.close(fig_bar)

                with col_right:
                    if len(chunks) > 1:
                        with plot_style():
                            fig_tl = plot_chunk_timeline(chunk_probs, chunks, class_names, [int(i) for i in sorted_indices[:4]])
                        st.pyplot(fig_tl, use_container_width=True)
                        plt.close(fig_tl)
                    else:
                        st.markdown("**Tabel Probabilitas Lengkap**")
                        st.dataframe(df_probs, use_container_width=True, hide_index=True)

                st.markdown("#### Peta Asal Wilayah Prediksi")
                coords = dict(REGION_COORDS)
                if scenario_cfg["suffix"] == "unified":
                    coords.update(PROVINCE_COORDS_OVERRIDE)
                map_rows = [
                    {
                        "lat": coords[c][0],
                        "lon": coords[c][1],
                        # radius in meters, scaled by song-level probability
                        "size": 15000 + float(song_probs[i]) * 250000,
                        "color": T["accent"] if i == top_idx else "#94A3B888",
                    }
                    for i, c in enumerate(class_names)
                    if c in coords
                ]
                st.map(pd.DataFrame(map_rows), latitude="lat", longitude="lon", size="size", color="color", zoom=3)
                st.caption(f"Titik biru = prediksi teratas (**{top_label}**); ukuran titik sebanding dengan probabilitas.")

                st.markdown("#### Visualisasi Sinyal & Spektrogram")
                with plot_style():
                    fig_wave = plot_waveform_and_spectrogram(proc_audio, chunks)
                st.pyplot(fig_wave, use_container_width=True)
                plt.close(fig_wave)

                with st.expander("Lihat Tabel Probabilitas Lengkap Seluruh Kelas"):
                    st.dataframe(df_probs, use_container_width=True, hide_index=True)

            except Exception as exc:
                st.error(f"Terjadi kendala saat memproses audio: {exc}")

# ===========================================================================
# TAB 2: MODEL EVALUATION & BENCHMARK VISUALIZATIONS
# ===========================================================================
with tab_eval:
    st.subheader("Perbandingan Kinerja HuBERT vs. Wav2Vec 2.0")

    comp_img = PROJECT_ROOT / "assets" / "model_comparison.png"
    if comp_img.exists():
        st.image(str(comp_img), use_container_width=True)

    eval_table = pd.DataFrame([
        ["7 Klaster Pulau", "HuBERT-Base", "Tuned (Optuna)", "43,95%", "40,53%", "54,84%", "50,08%", "50,96%"],
        ["7 Klaster Pulau", "Wav2Vec 2.0-Base", "Tuned (Optuna)", "44,03%", "39,08%", "53,76%", "48,47%", "48,29%"],
        ["7 Klaster Pulau", "HuBERT-Base", "Baseline (MARBLE)", "42,72%", "35,56%", "54,30%", "46,49%", "44,56%"],
        ["7 Klaster Pulau", "Wav2Vec 2.0-Base", "Baseline (MARBLE)", "40,05%", "32,19%", "48,92%", "38,16%", "38,58%"],
        ["38 Provinsi", "HuBERT-Base", "Tuned (Optuna)", "28,87%", "25,21%", "38,17%", "33,88%", "33,57%"],
        ["38 Provinsi", "Wav2Vec 2.0-Base", "Tuned (Optuna)", "28,17%", "24,42%", "37,10%", "33,33%", "33,10%"],
        ["38 Provinsi", "Wav2Vec 2.0-Base", "Baseline (MARBLE)", "21,10%", "14,52%", "28,49%", "20,38%", "21,36%"],
        ["38 Provinsi", "HuBERT-Base", "Baseline (MARBLE)", "19,73%", "11,94%", "25,27%", "14,02%", "16,43%"],
    ], columns=[
        "Skenario", "Model", "Konfigurasi", "Clip Acc", "Clip Macro-F1", "Song Acc", "Song Macro-F1", "Balanced Acc"
    ])
    st.dataframe(eval_table, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Detail Plot Eksperimen Model Aktif")
    st.caption(f"Menampilkan artefak evaluasi dari `{active_run_dir.relative_to(PROJECT_ROOT)}`")

    c_cm, c_lw = st.columns(2)
    cm_path = active_run_dir / "confusion_matrix_song.png"
    lw_path = active_run_dir / "layer_weights.png"
    lc_path = active_run_dir / "learning_curves.png"

    with c_cm:
        if cm_path.exists():
            st.image(str(cm_path), caption="Confusion Matrix Tingkat Lagu (Data Uji)", use_container_width=True)
    with c_lw:
        if lw_path.exists():
            st.image(str(lw_path), caption="Bobot Softmax Antar-Lapisan (13 Layer)", use_container_width=True)
        if lc_path.exists():
            st.image(str(lc_path), caption="Kurva Loss & Validation Macro-F1", use_container_width=True)

# ===========================================================================
# TAB 3: METHODOLOGY & DATASET OVERVIEW
# ===========================================================================
with tab_about:
    st.subheader("Koleksi Data Unified & Protokol Bebas Kebocoran Data")
    dist_img = PROJECT_ROOT / "assets" / "dataset_and_recall.png"
    if dist_img.exists():
        st.image(str(dist_img), use_container_width=True)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown(
            """
            #### Spesifikasi Pra-pemrosesan Audio
            - **Cakupan Koleksi:** 1.221 lagu daerah unik (~89,33 jam) yang mencakup seluruh 38 provinsi Indonesia.
            - **Zero Song-Level Leakage:** Seluruh segmen dari satu lagu induk (`song_id`) dikunci hanya pada satu *split* (`849 train` / `186 val` / `186 test`), sehingga model dievaluasi murni pada lagu yang belum pernah didengar.
            - **Standarisasi Sinyal:** 16.000 Hz mono PCM, normalisasi puncak tingkat lagu ke `0.95`, pemotongan jendela geser 5,0 detik (*hop* 2,5 detik), dan penyaringan bagian hening (`RMS < 0.005`).
            """
        )
    with col_m2:
        st.markdown(
            """
            #### Arsitektur Learnable Layer-Weighted Probe
            - **Ekstraksi Multi-Layer:** *Backbone* pralatih (`HuBERT-Base` / `Wav2Vec 2.0-Base`) dibekukan dan diekstraksi rata-rata temporalnya pada ke-13 lapisan tersembunyi `(13 x 768)`.
            - **Weighted Layer Sum:** Parameter bobot *softmax* mempelajari kontribusi tiap lapisan (lapisan awal `L0–L4` terbukti paling dominan menangkap *timbre* instrumen tradisional).
            - **Agregasi Tingkat Lagu:** Probabilitas seluruh segmen aktif dirata-ratakan (*mean probability pooling*) untuk menghasilkan prediksi akhir tingkat lagu yang jauh lebih stabil dibanding segmen tunggal.
            """
        )
