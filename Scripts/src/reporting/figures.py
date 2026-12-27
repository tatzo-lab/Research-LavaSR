"""図。スペクトログラムは周波数軸と dB のレンジを全パネルでそろえる。"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np


def spectrogram_db(audio: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 256) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy.signal import stft

    f, t, z = stft(audio, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return f, t, 20 * np.log10(np.abs(z) + 1e-10)


def plot_spectrograms(panels: Sequence[Tuple[str, np.ndarray]], sr: int, out: Path,
                      vmin: float = -110.0, vmax: float = -20.0, fmax_khz: float = 24.0,
                      hlines_khz: Sequence[float] = ()) -> Path:
    """panels は (見出し, 波形) の並び。全パネル同じ sr、同じ軸とカラーバーで並べる。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    im = None
    for ax, (title, audio) in zip(axes, panels):
        f, t, db = spectrogram_db(audio, sr)
        im = ax.pcolormesh(t, f / 1000, db, vmin=vmin, vmax=vmax, cmap="magma", shading="auto", rasterized=True)
        for h in hlines_khz:
            ax.axhline(h, color="white", lw=0.8, ls="--")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Time [s]")
        ax.set_ylim(0, fmax_khz)
    axes[0].set_ylabel("Frequency [kHz]")
    fig.colorbar(im, ax=list(axes), label="Level [dB]")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
