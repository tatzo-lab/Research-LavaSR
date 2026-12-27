"""実験に使う素材と重みの取得。どの素材を使うかは実験コード側が決める。"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np

from .loader import read_audio, resample

# LavaSR の重み（Apache-2.0）。snapshot_download はデモ動画までダウンロードするので、使う3ファイルだけ取得する。
LAVASR_BASE = "https://huggingface.co/YatharthS/LavaSR/resolve/main/"
LAVASR_FILES = {
    "enhancer_v2/config.yaml": None,
    "enhancer_v2/pytorch_model.bin": None,
    "denoiser/denoiser.bin": None,
}

# OpenSLR SLR83（CC BY-SA 4.0）。英国とアイルランドの英語の読み上げ音声、48kHz。ミッドランズ方言の女性と男性を使う。
SLR83_BASE = "https://openslr.elda.org/resources/83/"
SLR83_ZIPS = {"female": "midlands_english_female.zip", "male": "midlands_english_male.zip"}

# Hi-Fi TTS（CC BY 4.0）の dev.clean。44.1kHz のスタジオ品質の読み上げ音声。
HIFITTS_DEV_CLEAN = (
    "https://huggingface.co/datasets/MikhailT/hifi-tts/resolve/main/"
    "data/dev.clean-00000-of-00001-2202c1655cccc3db.parquet"
)

# SIGMOS（MIT）の重みと ICASSP 2024 SIG Challenge のブラインドセット。Git LFS 管理なので media から取る。
SIG_BASE = "https://media.githubusercontent.com/media/microsoft/SIG-Challenge/main/ICASSP2024/"
SIGMOS_NAME = "model-sigmos_1697718653_41d092e8-epo-200.onnx"
SIGMOS_SHA256 = "f939dcc1945055a435565b4369e27dafd0f87df3cea4e2ff6eb81225e52cc53b"


def download(url: str, dest: Path) -> Path:
    """未取得ならダウンロードする。取得済みならそのまま返す。"""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_lavasr(cache_dir: Path) -> Path:
    """LavaSR の重みを cache_dir/lavasr に置き、そのディレクトリを返す。"""
    root = Path(cache_dir) / "lavasr"
    for rel in LAVASR_FILES:
        download(LAVASR_BASE + rel, root / rel)
    return root


def fetch_sigmos(cache_dir: Path) -> Path:
    path = download(SIG_BASE + "sigmos/" + SIGMOS_NAME, Path(cache_dir) / SIGMOS_NAME)
    if sha256(path) != SIGMOS_SHA256:
        raise RuntimeError("SIGMOS の ONNX のハッシュが公式と一致しません")
    return path


def fetch_blind_clip(name: str, cache_dir: Path) -> Path:
    return download(SIG_BASE + "blind_data/" + name, Path(cache_dir) / "blind2024" / name)


def iter_parquet_audio(path: Path, columns: List[str]) -> Iterator[Dict]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    for rg in range(pf.metadata.num_row_groups):
        yield from pf.read_row_group(rg, columns=columns).to_pylist()


def load_slr83(cache_dir: Path, speakers: List[str], per_speaker: int) -> List[Tuple[str, np.ndarray]]:
    """話者ごとにファイル名順で per_speaker 本ずつ返す（48kHz）。話者 ID はファイル名の先頭2つ（mif_02484 など）。"""
    import zipfile

    out = []
    for gender, zname in SLR83_ZIPS.items():
        zpath = download(SLR83_BASE + zname, Path(cache_dir) / "slr83" / zname)
        with zipfile.ZipFile(zpath) as z:
            wavs = sorted(n for n in z.namelist() if n.endswith(".wav"))
            for s in speakers:
                mine = [n for n in wavs if Path(n).name.startswith(s + "_")][:per_speaker]
                for n in mine:
                    audio, sr = read_audio(z.read(n))
                    out.append((Path(n).stem, resample(audio, sr, 48_000)))
    order = {s: i for i, s in enumerate(speakers)}
    return sorted(out, key=lambda kv: (order["_".join(kv[0].split("_")[:2])], kv[0]))


def load_hifitts(cache_dir: Path, indices: List[int]) -> List[Tuple[str, np.ndarray]]:
    """Hi-Fi TTS のクリーン音声を 48kHz で返す。"""
    path = download(HIFITTS_DEV_CLEAN, Path(cache_dir) / "hifitts_dev_clean.parquet")
    wanted, out = set(indices), []
    for i, row in enumerate(iter_parquet_audio(path, ["audio", "file"])):
        if i in wanted:
            audio, sr = read_audio(row["audio"]["bytes"])
            out.append((Path(str(row["file"])).stem, resample(audio, sr, 48_000)))
        if len(out) == len(wanted):
            break
    return out
