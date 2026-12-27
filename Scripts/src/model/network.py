"""公開実装の LavaEnhance2 を組み立て、帯域拡張器と雑音除去器を取り出す。"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch


def build_models(model_dir: Path, threads: int = 1) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """(Vocos 型の帯域拡張器, UL-UNAS 型の雑音除去器) を CPU で返す。"""
    from LavaSR.model import LavaEnhance2

    torch.set_num_threads(threads)
    lava = LavaEnhance2(str(model_dir), "cpu")
    return lava.bwe_model.bwe_model, lava.denoiser_model.model


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
