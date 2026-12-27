"""実験の設定と結果。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class RunConfig:
    name: str
    threads: int = 1
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    name: str
    rows: List[Dict[str, Any]] = field(default_factory=list)
