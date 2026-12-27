"""結果の行を CSV と Markdown の表にする。"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence


def write_csv(rows: List[Dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def markdown_table(rows: List[Dict], columns: Sequence[str], fmt: str = "{:.3f}") -> str:
    def cell(v):
        return fmt.format(v) if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(r[c]) for c in columns) + " |" for r in rows]
    return "\n".join(lines)
