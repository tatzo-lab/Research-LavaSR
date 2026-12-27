"""通常動作：SLR83 の読み上げ音声を 8/12/16kHz に下げ、48kHz に戻したときの LSD を測る。

    python demo.py            # 5話者 × 8発話
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.dataset import band_limit, fetch_lavasr, load_slr83, resample, write_audio
from src.evaluation import lsd
from src.model import LavaPipeline, count_params
from src.reporting import markdown_table, plot_spectrograms, write_csv
from src.schemas import EnhanceOptions, RunConfig

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
SPEAKERS = ["mif_02484", "mif_03397", "mim_02484", "mim_03397", "mim_04310"]   # SLR83 ミッドランズ方言の全話者（女性2人、男性3人）
RATES = [8000, 12000, 16000]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-speaker", type=int, default=8)
    ap.add_argument("--cache", default=str(HERE / "exp" / "cache"))
    args = ap.parse_args()
    cfg = RunConfig(name="demo", params={"rates": RATES, "per_speaker": args.per_speaker})

    pipe = LavaPipeline(fetch_lavasr(Path(args.cache)), threads=cfg.threads)
    print(f"帯域拡張器 {count_params(pipe.vocos):,} パラメータ / 雑音除去器 {count_params(pipe.denoiser):,} パラメータ")
    clips = load_slr83(Path(args.cache), SPEAKERS, args.per_speaker)
    print(f"{len(clips)} 発話, 合計 {sum(len(x) for _, x in clips) / 48000:.1f} 秒")

    rows = []
    for rate in RATES:
        acc = {"sinc": [], "no_refiner": [], "lavasr": []}
        for _, x in clips:
            low, r = band_limit(x, rate)
            acc["sinc"].append(lsd(x, resample(low, r, 48000)))
            acc["no_refiner"].append(lsd(x, pipe.run(low, r, EnhanceOptions(refiner=False))))
            acc["lavasr"].append(lsd(x, pipe.run(low, r, EnhanceOptions())))
        rows.append({"input": f"{rate // 1000}kHz", **{k: float(np.mean(v)) for k, v in acc.items()}})
    write_csv(rows, HERE / "exp" / "demo_lsd.csv")
    print(markdown_table(rows, ["input", "sinc", "no_refiner", "lavasr"]))

    # 記事で使う1発話：8kHz の入力と出力
    name, x = clips[0]
    low, r = band_limit(x, 8000)
    y = pipe.run(low, r, EnhanceOptions())
    write_audio(DOCS / "audio" / "demo_original_48k.wav", x, 48000)
    write_audio(DOCS / "audio" / "demo_input_8k.wav", low, 8000)
    write_audio(DOCS / "audio" / "demo_output_48k.wav", y, 48000)
    plot_spectrograms([("Original 48 kHz", x), ("Input 8 kHz (sinc to 48k)", resample(low, r, 48000)),
                       ("LavaSR output", y)], 48000, DOCS / "images" / "demo_spec.png", hlines_khz=[4])
    print(f"例：{name} {len(x) / 48000:.2f}秒 LSD {lsd(x, y):.3f}")


if __name__ == "__main__":
    main()
