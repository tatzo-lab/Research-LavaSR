"""論文 3.4 節の Log-Spectral Distance。STFT の設定は論文に記載がないため 2048/512 のハン窓にした。"""
from __future__ import annotations

import numpy as np
import torch


def lsd(ref: np.ndarray, est: np.ndarray, n_fft: int = 2048, hop: int = 512, eps: float = 1e-8,
        sr: int = 48_000, fmax: float | None = None) -> float:
    """フレームごとに log10 パワーの差の二乗平均平方根を取り、フレームで平均する。fmax を渡すとその周波数未満のビンで測る。"""
    n = min(len(ref), len(est))
    win = torch.hann_window(n_fft)

    def power(x: np.ndarray) -> torch.Tensor:
        s = torch.stft(torch.from_numpy(np.ascontiguousarray(x[:n], dtype=np.float32)),
                       n_fft, hop, window=win, return_complex=True)
        return s.abs() ** 2

    d = torch.log10(power(ref) + eps) - torch.log10(power(est) + eps)
    if fmax is not None:
        d = d[: int(fmax / (sr / 2) * (n_fft // 2)) + 1]
    return float(torch.sqrt((d**2).mean(dim=0)).mean())
