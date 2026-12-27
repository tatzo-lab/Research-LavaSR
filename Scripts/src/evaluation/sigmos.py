"""SIGMOS（ICASSP 2024 SIG Challenge の品質推定器）。公開実装 sigmos.py と同じ前処理。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.fft

from ..schemas import Scores

DIMENSIONS = ("COL", "DISC", "LOUD", "NOISE", "REVERB", "SIG", "OVRL")
DFT, HOP = 960, 480
WINDOW = np.sqrt(np.hanning(DFT + 1)[:-1]).astype(np.float32)


class Sigmos:
    sampling_rate = 48_000

    def __init__(self, weights: Path, threads: int = 1):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.inter_op_num_threads, o.intra_op_num_threads = 1, threads
        self.session = ort.InferenceSession(str(weights), o, providers=["CPUExecutionProvider"])

    def run(self, audio: np.ndarray, sr: int) -> Scores:
        import librosa

        if sr != self.sampling_rate:
            raise ValueError("SIGMOS には 48kHz の音声を渡す")
        x = audio.astype(np.float32)
        last = len(x) % HOP or HOP
        frames = librosa.util.frame(np.pad(x, (DFT - HOP, DFT - last)), frame_length=DFT, hop_length=HOP, axis=0)
        spec = scipy.fft.rfft(frames * WINDOW, n=DFT).astype(np.complex64)
        ri = spec.view(np.float32).reshape(spec.shape + (2,)).swapaxes(-1, -2)
        p2 = np.maximum((ri * ri).sum(axis=-2, keepdims=True), 1e-12)
        feats = np.concatenate((np.power(p2, 0.15), np.power(p2, -0.35) * ri), axis=-2)
        feats = np.expand_dims(np.transpose(feats, (1, 0, 2)), 0)
        out = self.session.run(None, {self.session.get_inputs()[0].name: feats})[0][0]
        return {d: float(v) for d, v in zip(DIMENSIONS, out)}
