"""論文 2.3 節の Linkwitz-Riley 型リファイナ。公開実装 FastLRMerge と同じ計算。"""
from __future__ import annotations

import torch


def crossover_mask(n_bins: int, cutoff: float, sr: int = 48_000, transition_bins: int = 1024) -> torch.Tensor:
    """カットオフの前後 transition_bins 本で 0→1 に移る 3t^2-2t^3 の重み。"""
    t = (torch.linspace(-1, 1, steps=transition_bins) + 1) / 2
    fade = 3 * t**2 - 2 * t**3
    center = int(cutoff / (sr / 2) * n_bins)
    start = max(0, center - transition_bins // 2)
    end = min(n_bins, center + transition_bins // 2)
    mask = torch.ones(n_bins)
    mask[:start] = 0
    mask[start:end] = fade[: end - start]
    return mask


def lr_merge(generated: torch.Tensor, low_band: torch.Tensor, cutoff: float,
             sr: int = 48_000, transition_bins: int = 1024) -> torch.Tensor:
    """信号全体を1回の rFFT にかけ、低域を low_band、高域を generated から取って足し合わせる。"""
    G = torch.fft.rfft(generated, dim=-1)
    L = torch.fft.rfft(low_band, dim=-1)
    M = crossover_mask(G.size(-1), cutoff, sr, transition_bins).to(G.dtype)
    return torch.fft.irfft(L + (G - L) * M, n=generated.size(-1), dim=-1)


def transition_width_hz(n_samples: int, sr: int = 48_000, transition_bins: int = 1024) -> float:
    """rFFT のビン幅は sr / n_samples なので、遷移帯の幅は入力の長さに反比例する。"""
    return transition_bins * sr / n_samples
