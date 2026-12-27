"""公開実装が規定する入力加工。load_audio と同じく、どの入力もいったん 16kHz にそろえる。"""
from __future__ import annotations

import numpy as np
import torch
import torchaudio

MODEL_SR = 16_000
OUTPUT_SR = 48_000


def to_tensor(audio: np.ndarray, sr: int, target_sr: int) -> torch.Tensor:
    """sinc 補間で target_sr にして [1, T] のテンソルにする。"""
    x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
    return x if sr == target_sr else torchaudio.functional.resample(x, sr, target_sr)


def to_model_input(audio: np.ndarray, sr: int) -> torch.Tensor:
    """任意のレートの音声を 16kHz にする。8kHz を超える成分はここで消える。"""
    return to_tensor(audio, sr, MODEL_SR)


def default_cutoff(sr: int) -> int:
    """公開実装の既定。入力のサンプリングレートの半分をクロスオーバーの中心にする。"""
    return sr // 2
