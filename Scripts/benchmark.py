"""推論速度とメモリ：8kHz の読み上げ音声を長さだけ変えて処理し、時間とピークRSSを測る。

    python benchmark.py               # 1 / 4 / 10 / 30 / 60 秒、1スレッドと4スレッド
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from src.dataset import band_limit, fetch_lavasr, fit_length, load_slr83, write_audio
from src.evaluation import peak_rss_mb, time_call
from src.model import LavaPipeline, MODEL_SR, OUTPUT_SR, default_cutoff, to_model_input, to_tensor, transition_width_hz
from src.reporting import markdown_table, plot_spectrograms, write_csv
from src.schemas import EnhanceOptions, RunConfig

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
CACHE = HERE / "exp" / "cache"
LENGTHS = [1, 4, 10, 30, 60]
RATE = 8000


def make_input(seconds: int) -> np.ndarray:
    """SLR83 の1話者の発話をつないで 60 秒にし、8kHz に下げてから先頭 seconds 秒を切り出す。"""
    clips = load_slr83(CACHE, ["mim_04310"], 40)
    long48 = fit_length(np.concatenate([x for _, x in clips]), 60 * 48000)
    low, _ = band_limit(long48, RATE)
    return low[: seconds * RATE]


def child(seconds: int, denoise: bool) -> None:
    """別プロセスで1回だけ推論し、ピークRSSを返す。入力は wav から読むのでデータ読み込みの分は入らない。"""
    import soundfile as sf

    x, _ = sf.read(CACHE / f"bench_{seconds}s.wav", dtype="float32")
    pipe = LavaPipeline(fetch_lavasr(CACHE))
    base = peak_rss_mb()
    if seconds > 0:
        pipe.run(x, RATE, EnhanceOptions(denoise=denoise))
    print(json.dumps({"rss": peak_rss_mb(), "load": base}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", type=int)
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    if args.child is not None:
        return child(args.child, args.denoise)
    cfg = RunConfig(name="benchmark", params={"lengths": LENGTHS, "rate": RATE, "repeats": args.repeats})

    inputs = {s: make_input(s) for s in LENGTHS}
    for s, x in inputs.items():
        write_audio(CACHE / f"bench_{s}s.wav", x, RATE)
    model_dir = fetch_lavasr(CACHE)

    rows = []
    for threads in (1, 4):
        pipe = LavaPipeline(model_dir, threads=threads)
        for s in LENGTHS:
            x = inputs[s]
            full = time_call(lambda: pipe.run(x, RATE, EnhanceOptions()), repeats=args.repeats)
            dn = time_call(lambda: pipe.run(x, RATE, EnhanceOptions(denoise=True)), repeats=args.repeats)
            base = to_tensor(to_model_input(x, RATE)[0].numpy(), MODEL_SR, OUTPUT_SR)
            gen = time_call(lambda: pipe.generate(base), repeats=args.repeats)   # 論文と同じくリサンプリングを除く
            rows.append({"threads": threads, "seconds": s, "generate_ms": gen["median"] * 1000,
                         "full_ms": full["median"] * 1000, "denoise_ms": dn["median"] * 1000,
                         "rtf_full": full["median"] / s,
                         "full_min_ms": full["min"] * 1000, "full_max_ms": full["max"] * 1000})
            print(rows[-1], flush=True)
    write_csv(rows, HERE / "exp" / "benchmark_time.csv")
    print(markdown_table(rows, ["threads", "seconds", "generate_ms", "full_ms", "denoise_ms", "rtf_full"], "{:.4g}"))

    mem = []
    for s in [0] + LENGTHS:
        if s == 0:
            write_audio(CACHE / "bench_0s.wav", inputs[1][:RATE], RATE)
        r = {"seconds": s}
        for dn in (False, True):
            cmd = [sys.executable, __file__, "--child", str(s)] + (["--denoise"] if dn else [])
            out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=HERE).stdout.strip().splitlines()[-1])
            r["rss_denoise" if dn else "rss_mb"] = out["rss"]
        r["transition_hz"] = transition_width_hz(s * OUTPUT_SR) if s else float("nan")
        mem.append(r)
        print(r, flush=True)
    write_csv(mem, HERE / "exp" / "benchmark_memory.csv")
    print(markdown_table(mem, ["seconds", "rss_mb", "rss_denoise", "transition_hz"], "{:.0f}"))

    # 公開実装の batch=True（README が長い音声向けに勧める指定）の出力長
    from LavaSR.model import LavaEnhance2
    from LavaSR.enhancer.linkwitz_merge import FastLRMerge

    lava = LavaEnhance2(str(model_dir), "cpu")
    lava.bwe_model.lr_refiner = FastLRMerge(cutoff=default_cutoff(RATE), transition_bins=1024)
    batch_rows = []
    for s in (4, 10):
        x16 = to_model_input(inputs[s], RATE)
        n0 = lava.enhance(x16, denoise=False, batch=False).shape[0]
        n1 = lava.enhance(x16, denoise=False, batch=True).shape[0]
        batch_rows.append({"seconds": s, "batch_false_s": n0 / OUTPUT_SR, "batch_true_s": n1 / OUTPUT_SR})
    print(markdown_table(batch_rows, ["seconds", "batch_false_s", "batch_true_s"], "{:.2f}"))
    write_csv(batch_rows, HERE / "exp" / "benchmark_batch.csv")

    # 記事で使う代表条件：10秒
    pipe = LavaPipeline(model_dir, threads=1)
    y = pipe.run(inputs[10], RATE, EnhanceOptions())
    write_audio(DOCS / "audio" / "bench_input_10s_8k.wav", inputs[10], RATE)
    write_audio(DOCS / "audio" / "bench_output_10s_48k.wav", y, OUTPUT_SR)
    plot_spectrograms([("Input 8 kHz (sinc to 48k)", to_tensor(inputs[10], RATE, OUTPUT_SR)[0].numpy()),
                       ("LavaSR output", y)], OUTPUT_SR, DOCS / "images" / "bench_spec.png", hlines_khz=[4])


if __name__ == "__main__":
    main()
