"""任意のレートの音声から 48kHz の音声を出す。公開実装 LavaEnhance.enhance と同じ順序。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..schemas import EnhanceOptions
from .network import build_models
from .postprocess import lr_merge
from .preprocess import MODEL_SR, OUTPUT_SR, default_cutoff, to_model_input, to_tensor


class LavaPipeline:
    output_sr = OUTPUT_SR

    def __init__(self, model_dir: Path, threads: int = 1):
        self.vocos, self.denoiser = build_models(model_dir, threads)

    @torch.inference_mode()
    def generate(self, base48: torch.Tensor) -> torch.Tensor:
        """48kHz 入力の 0〜8kHz のメル特徴から、全帯域の波形を1回の順伝播で作る。"""
        feats = self.vocos.feature_extractor(base48)   # [1, 80, フレーム]
        hidden = self.vocos.backbone(feats)            # ConvNeXt ブロック8段
        return self.vocos.head(hidden)                 # 振幅と位相を予測して iSTFT

    @torch.inference_mode()
    def run(self, audio: np.ndarray, sr: int, opts: EnhanceOptions) -> np.ndarray:
        x16 = to_model_input(audio, sr)
        if opts.denoise:
            x16 = self.denoiser(x16)
        base = to_tensor(x16[0].numpy(), MODEL_SR, OUTPUT_SR)
        pred = self.generate(base)
        n = min(pred.shape[1], base.shape[1])
        if not opts.refiner:
            return pred[0, :n].numpy()
        low = base
        if opts.anchor == "original":
            low = to_tensor(audio, sr, OUTPUT_SR)
            n = min(n, low.shape[1])
        cutoff = opts.cutoff or default_cutoff(sr)
        return lr_merge(pred[:, :n].float(), low[:, :n].float(), cutoff)[0].numpy()
