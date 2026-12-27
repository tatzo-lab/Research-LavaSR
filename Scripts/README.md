# Scripts

LavaSR（Interspeech 2026）を CPU で動かす実験コードです。

## 環境構築

```bash
conda create -n lavasr python=3.11 -y && conda activate lavasr
pip install -r requirements.txt   # 公開実装 LavaSR と Vocos は git から入る
```

## 実行

| スクリプト | 記事の節 | 内容 |
|---|---|---|
| `demo.py` | 動作実験：英国英語の読み上げ音声（SLR83） | SLR83 を 8/12/16kHz に下げ、sinc 補間・リファイナなし・LavaSR の LSD を測定する |
| `real_data.py` | 動作実験：学習データと違う音声 | Hi-Fi TTS、電話の音質に加工した SLR83、24/32kHz 入力、ブラインドセットの実録音（SIGMOS で採点）、雑音を加えた Hi-Fi TTS |
| `benchmark.py` | メモリ、推論速度 | 1〜60 秒の入力で時間とピーク RSS、`batch=True` の出力長 |

```bash
PYTHONPATH=. python demo.py
PYTHONPATH=. python real_data.py
PYTHONPATH=. python benchmark.py
```

結果の CSV は `exp/`、記事で使う図と音声は `../docs/images/`、`../docs/audio/` に書き出します。
`exp/cache/` に重みとデータを保存し、2回目からはここから読みます。SLR83 の2ファイルは合わせて約 270MB です。

## src/ の構成

| フォルダ | 内容 | 使うフォルダ |
|---|---|---|
| `schemas/` | `EnhanceOptions`、`Enhancer` / `QualityEstimator` プロトコル、`RunConfig` / `RunResult` | なし |
| `dataset/` | 音声の読み書きとリサンプリング、劣化処理（帯域制限、電話の音質への加工）、素材と重みの取得 | `schemas` |
| `model/` | 公開実装からのモデル構築、16kHz への入力加工、生成、Linkwitz-Riley 型リファイナ | `schemas` |
| `evaluation/` | LSD、SIGMOS、時間とピーク RSS の計測 | `schemas` |
| `reporting/` | スペクトログラムの図、CSV と Markdown の表 | なし |

別のモデルに差し替えるときは `src/model/` を書き換えます。

## 素材と重み

| 素材 | 取得元 | ライセンス |
|---|---|---|
| LavaSR の公開実装と重み | github.com/ysharma3501/LavaSR、huggingface.co/YatharthS/LavaSR | Apache-2.0 |
| OpenSLR SLR83（48kHz） | openslr.elda.org の midlands_english_female.zip と midlands_english_male.zip | CC BY-SA 4.0 |
| Hi-Fi TTS dev.clean | huggingface.co/datasets/MikhailT/hifi-tts | CC BY 4.0 |
| SIGMOS のコードと重み | github.com/microsoft/SIG-Challenge（Git LFS を media.githubusercontent.com から取得） | MIT |
| ICASSP 2024 SIG Challenge のブラインドセット | 同上 | 配布元の README は、データセットを Microsoft が受け取ったときの条件で提供するとしている。再配布の条件を確認できていないため、採点だけに使い、録音はリポジトリに含めない |

重みは、デモ動画を含めないよう `snapshot_download` を使わず、使う3ファイルを `resolve` の URL から取得します。
取得時点の SHA-256 です。

| ファイル | SHA-256 |
|---|---|
| enhancer_v2/pytorch_model.bin | d100db961b2c125d77a52a12215c689e44cd9926a72f117513395b7e25e6de12 |
| enhancer_v2/config.yaml | 0d970f5cdc1913730c417b49e476bb09bb8b874583d113f71a7f10c8bb3a4b7d |
| denoiser/denoiser.bin | 20556014835fe3ac4a2976a844ed12fc2a3aca79f92b89a4ad9991b8de15aed9 |

[調査ドキュメント](../docs/LavaSR.md)
