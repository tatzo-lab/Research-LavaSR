"""実環境での動作：sinc 補間でレートを下げただけの入力と違う音声で試す。

    python real_data.py
      1. 別コーパス   Hi-Fi TTS（別の話者と録音環境）を 8kHz に下げる
      2. 電話の音質   300〜3400Hz の帯域通過と μ-law 量子化
      3. 高いレート   24kHz / 32kHz の入力（公開実装は 16kHz に下げてから処理する）
      4. 実録音       SIG Challenge のブラインドセット。雑音除去の有無で SIGMOS を比べる
      5. 雑音入り     Hi-Fi TTS にピンク雑音を加え、雑音除去の前後の音声を保存する
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.dataset import (add_noise, band_limit, fetch_blind_clip, fetch_lavasr, fetch_sigmos, load_hifitts, load_slr83,
                         read_audio, resample, telephone, write_audio)
from src.evaluation import Sigmos, lsd
from src.model import LavaPipeline
from src.reporting import markdown_table, plot_spectrograms, write_csv
from src.schemas import EnhanceOptions, RunConfig

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
CACHE = HERE / "exp" / "cache"
SPEAKERS = ["mif_02484", "mif_03397", "mim_02484", "mim_03397", "mim_04310"]   # SLR83 ミッドランズ方言の全話者（女性2人、男性3人）
# ブラインドセットをファイル名順に並べた先頭20本（雑音・残響・帯域制限などが混在する実録音）
BLIND = [
    "000e74c5-8a15-4dc6-b226-65cfe541e569", "00819efb-5194-44ca-ad15-7504c49619a8",
    "00ddf01f-2dbd-4a53-a299-b4d71db645a7", "00f9d3ad-813d-4ab2-895b-715f1b37e402",
    "01492411-52e7-494d-a2ff-b0404ea1d7ef", "01b56d03-c0f2-4fb4-a4d5-45dd065559be",
    "01c69d6f-bcc2-40a2-98a9-017f3c587868", "01d616a5-a47d-449e-a0a4-336bd009e4da",
    "024131c0-4248-4b3a-96e7-2ad0cca899f0", "02ece67b-1c37-4150-86b9-e6046dd212f4",
    "036e67da-89e7-4e5c-a225-ce4d9ab95d82", "03ad5a06-7973-47c1-aad6-70caec9609da",
    "03b4b523-6b19-4475-9f34-999b1922790a", "03bfad75-dab7-4455-9aaa-331af7051540",
    "0426c760-cba5-4790-8d9c-6fcef3f670d4", "046ca1cc-a47b-4bee-b137-f81838526ad6",
    "04def17d-f0d0-462a-a175-9b12a02c3e1f", "051702fb-f588-438c-95ea-08fb500f1675",
    "05a97212-b05f-4769-a108-5c6ed1572e4c", "0603ddcb-efaf-4d71-af98-7a776320ea5b",
]
SIG_DIMS = ["NOISE", "COL", "SIG", "OVRL"]


def corpus_and_phone(pipe: LavaPipeline) -> list:
    """1と2：sinc 補間と LavaSR の LSD を比べる。Hi-Fi TTS は 20kHz 付近から上が空なので、0〜16kHz と 0〜4kHz で測る。"""
    rows = []
    sets = {
        "SLR83 8kHz": (load_slr83(CACHE, SPEAKERS, 2), lambda x: band_limit(x, 8000)),
        "Hi-Fi TTS 8kHz": (load_hifitts(CACHE, list(range(10))), lambda x: band_limit(x, 8000)),
        "SLR83 電話の音質": (load_slr83(CACHE, SPEAKERS, 2), telephone),
    }
    for label, (clips, degrade) in sets.items():
        acc = []
        for _, x in clips:
            low, r = degrade(x)
            s, y = resample(low, r, 48000), pipe.run(low, r, EnhanceOptions())
            acc.append([lsd(x, s, fmax=16000), lsd(x, y, fmax=16000), lsd(x, s, fmax=4000), lsd(x, y, fmax=4000)])
        m = np.mean(acc, axis=0)
        rows.append({"data": label, "clips": len(clips), "sinc_16k": float(m[0]), "lavasr_16k": float(m[1]),
                     "sinc_4k": float(m[2]), "lavasr_4k": float(m[3])})
    # 電話の音質に加工した音声の入出力
    name, x = sets["SLR83 電話の音質"][0][0]
    low, r = telephone(x)
    y = pipe.run(low, r, EnhanceOptions())
    write_audio(DOCS / "audio" / "real_phone_input_8k.wav", low, r)
    write_audio(DOCS / "audio" / "real_phone_output_48k.wav", y, 48000)
    plot_spectrograms([("Original 48 kHz", x), ("Telephone 8 kHz", resample(low, r, 48000)), ("LavaSR output", y)],
                      48000, DOCS / "images" / "real_phone_spec.png", fmax_khz=8, hlines_khz=[0.3, 3.4, 4])
    return rows


def high_rates(pipe: LavaPipeline) -> list:
    """3：24kHz と 32kHz の入力。クロスオーバーの位置と低域に使う信号を変える。"""
    clips = load_slr83(CACHE, SPEAKERS, 2)
    variants = {
        "公開実装の既定": EnhanceOptions(),
        "cutoff=8kHz": EnhanceOptions(cutoff=8000),
        "低域に元の入力": EnhanceOptions(anchor="original"),
    }
    rows = []
    for rate in (16000, 24000, 32000):
        r = {"input": f"{rate // 1000}kHz"}
        lows = [(x, band_limit(x, rate)[0]) for _, x in clips]
        r["sinc"] = float(np.mean([lsd(x, resample(low, rate, 48000)) for x, low in lows]))
        for k, o in variants.items():
            r[k] = float(np.mean([lsd(x, pipe.run(low, rate, o)) for x, low in lows]))
        rows.append(r)
    x = clips[0][1]
    low, _ = band_limit(x, 24000)
    a = pipe.run(low, 24000, EnhanceOptions())
    b = pipe.run(low, 24000, EnhanceOptions(anchor="original"))
    write_audio(DOCS / "audio" / "real_24k_input.wav", low, 24000)
    write_audio(DOCS / "audio" / "real_24k_default.wav", a, 48000)
    write_audio(DOCS / "audio" / "real_24k_anchor.wav", b, 48000)
    plot_spectrograms([("Input 24 kHz (sinc to 48k)", resample(low, 24000, 48000)), ("Default", a),
                       ("Low band from original", b)], 48000, DOCS / "images" / "real_24k_spec.png",
                      hlines_khz=[8, 12])
    return rows


def blind_set(pipe: LavaPipeline) -> list:
    """4：実録音。公開実装の load_audio の既定（input_sr=16000）と同じく cutoff=8kHz で処理する。"""
    sig = Sigmos(fetch_sigmos(CACHE))
    per_clip = []
    for name in BLIND:
        x, sr = read_audio(fetch_blind_clip(name + ".wav", CACHE))
        x = resample(x, sr, 48000)
        outs = {"原音": x,
                "LavaSR": pipe.run(x, 48000, EnhanceOptions(cutoff=8000)),
                "LavaSR+雑音除去": pipe.run(x, 48000, EnhanceOptions(cutoff=8000, denoise=True))}
        for k, y in outs.items():
            per_clip.append({"clip": name, "variant": k, "seconds": len(x) / 48000, **sig.run(y, 48000)})
    write_csv(per_clip, HERE / "exp" / "real_blind_sigmos.csv")
    rows = []
    for k in ("原音", "LavaSR", "LavaSR+雑音除去"):
        sel = [p for p in per_clip if p["variant"] == k]
        rows.append({"variant": k, **{d: float(np.mean([p[d] for p in sel])) for d in SIG_DIMS}})
    return rows


def noisy_speech(pipe: LavaPipeline) -> list:
    """5：雑音除去の前後を聴き比べる音声。Hi-Fi TTS（CC BY 4.0）の発話をつなぎ、自作のピンク雑音を加える。"""
    gap = np.zeros(int(0.3 * 48000), dtype=np.float32)
    clips = load_hifitts(CACHE, [0, 1, 2, 3])
    clean = np.concatenate([np.concatenate([x, gap]) for _, x in clips])[: 8 * 48000]
    noisy = add_noise(clean, 10)
    peak = max(1.0, float(np.abs(noisy).max()) / 0.99)          # 書き出しで音が割れないようにそろえて下げる
    clean, noisy = clean / peak, noisy / peak
    outs = {"雑音なし": clean, "雑音入り": noisy,
            "LavaSR": pipe.run(noisy, 48000, EnhanceOptions(cutoff=8000)),
            "LavaSR+雑音除去": pipe.run(noisy, 48000, EnhanceOptions(cutoff=8000, denoise=True))}
    y = outs["LavaSR+雑音除去"]
    write_audio(DOCS / "audio" / "real_noisy_input.wav", noisy, 48000)
    write_audio(DOCS / "audio" / "real_noisy_output.wav", y, 48000)
    plot_spectrograms([("Clean", clean), ("Pink noise SNR 10 dB", noisy), ("LavaSR + denoise", y)], 48000,
                      DOCS / "images" / "real_noisy_spec.png", hlines_khz=[8])
    sig = Sigmos(fetch_sigmos(CACHE))
    print("使った発話:", [n for n, _ in clips], f"{len(clean) / 48000:.1f}秒")
    return [{"variant": k, **{d: float(v) for d, v in sig.run(x, 48000).items() if d in SIG_DIMS}} for k, x in outs.items()]


def main() -> None:
    cfg = RunConfig(name="real_data")
    pipe = LavaPipeline(fetch_lavasr(CACHE), threads=cfg.threads)
    a = corpus_and_phone(pipe)
    write_csv(a, HERE / "exp" / "real_lsd.csv")
    print(markdown_table(a, ["data", "clips", "sinc_16k", "lavasr_16k", "sinc_4k", "lavasr_4k"]))
    b = high_rates(pipe)
    write_csv(b, HERE / "exp" / "real_rates.csv")
    print(markdown_table(b, list(b[0].keys())))
    c = blind_set(pipe)
    write_csv(c, HERE / "exp" / "real_blind.csv")
    print(markdown_table(c, ["variant"] + SIG_DIMS, "{:.2f}"))
    d = noisy_speech(pipe)
    write_csv(d, HERE / "exp" / "real_noisy.csv")
    print(markdown_table(d, ["variant"] + SIG_DIMS, "{:.2f}"))


if __name__ == "__main__":
    main()
