"""音声の読み書きと形の調整。論文を読まなくても書ける処理だけを置く。"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio


def read_audio(src: Union[str, Path, bytes]) -> Tuple[np.ndarray, int]:
    """ファイルパスかバイト列を読み、モノラルの float32 とサンプリングレートを返す。"""
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    audio, sr = sf.read(src, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio, sr


def resample(audio: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """公開実装と同じ torchaudio の sinc 補間でリサンプリングする。"""
    if sr == target_sr:
        return audio.astype(np.float32)
    x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    return torchaudio.functional.resample(x, sr, target_sr).numpy()


def fit_length(audio: np.ndarray, n: int) -> np.ndarray:
    """繰り返しで n サンプルに伸ばすか、先頭から切り出す。"""
    if len(audio) >= n:
        return audio[:n]
    return np.tile(audio, int(np.ceil(n / len(audio))))[:n]


def write_audio(path: Union[str, Path], audio: np.ndarray, sr: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
    return path
