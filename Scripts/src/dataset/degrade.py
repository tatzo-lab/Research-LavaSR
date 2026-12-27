"""実験の入力を作る劣化処理。"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .loader import resample


def band_limit(audio48: np.ndarray, rate: int) -> Tuple[np.ndarray, int]:
    """論文と同じく、48kHz の音声を sinc 補間で rate に下げる。"""
    return resample(audio48, 48_000, rate), rate


def telephone(audio48: np.ndarray, low: float = 300.0, high: float = 3400.0) -> Tuple[np.ndarray, int]:
    """電話の音質に加工する：8kHz に下げ、300〜3400Hz の帯域通過と 8bit μ-law の量子化をかける。"""
    x = resample(audio48, 48_000, 8_000)
    sos = butter(4, [low, high], btype="bandpass", fs=8_000, output="sos")
    x = sosfiltfilt(sos, x)
    mu = 255.0
    y = np.sign(x) * np.log1p(mu * np.minimum(np.abs(x), 1.0)) / np.log1p(mu)
    y = np.round((y + 1) / 2 * mu) / mu * 2 - 1                         # 256段に量子化
    x = np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu
    return x.astype(np.float32), 8_000


def pink_noise(n: int, seed: int = 0) -> np.ndarray:
    """1/f のパワースペクトルをもつ雑音。計算だけで作るので、録音の権利が関わらない。"""
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spec[0] = 0
    spec[1:] /= np.sqrt(np.arange(1, len(spec)))
    return np.fft.irfft(spec, n).astype(np.float32)


def add_noise(audio: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """音声全体の RMS を基準に、SNR が snr_db になる大きさのピンク雑音を加える。"""
    noise = pink_noise(len(audio), seed)
    gain = np.sqrt(np.mean(audio ** 2) / np.mean(noise ** 2)) * 10 ** (-snr_db / 20)
    return (audio + gain * noise).astype(np.float32)
