"""ほかの全フォルダが使う型とプロトコル。"""
from __future__ import annotations

from typing import Dict, Literal, Optional, Protocol

import numpy as np
from pydantic import BaseModel

Scores = Dict[str, float]


class EnhanceOptions(BaseModel):
    """推論の指定。実験側は RunConfig.params に持たせる。"""

    denoise: bool = False          # UL-UNAS で雑音を除いてから帯域拡張する
    refiner: bool = True           # Linkwitz-Riley 型のクロスオーバーで低域を入力に差し戻す
    cutoff: Optional[int] = None   # クロスオーバーの中心周波数。None なら入力のサンプリングレートの半分
    anchor: Literal["model_input", "original"] = "model_input"
    # model_input: 公開実装と同じく、16kHz に下げた入力を低域に使う
    # original:    元のサンプリングレートのまま 48kHz に上げた入力を低域に使う


class Enhancer(Protocol):
    """任意のサンプリングレートの音声を受け取り、48kHz の音声を返すもの。"""

    output_sr: int

    def run(self, audio: np.ndarray, sr: int, opts: EnhanceOptions) -> np.ndarray: ...


class QualityEstimator(Protocol):
    """音声1本から品質の推定値を返すもの。"""

    sampling_rate: int

    def run(self, audio: np.ndarray, sr: int) -> Scores: ...
