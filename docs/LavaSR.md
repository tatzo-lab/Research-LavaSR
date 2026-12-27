# 音声の高音域を補うLavaSR

## 論文概要

| 項目 | 内容 |
|---|---|
| 論文 | LavaSR: Fast and Flexible Audio Bandwidth Extension via Vocos |
| 著者所属 | Yatharth Sharma（個人研究者） |
| 学会 | Interspeech 2026 |
| リンク | https://www.isca-archive.org/interspeech_2026/sharma26c_interspeech.html |

帯域拡張モデルLavaSRの論文を解説し、公開実装をCPUで動かして、英国英語の読み上げ音声、それを電話の音質に加工した音声、実録音で試します。

## 3行まとめ

- **背景と課題：** 拡散モデルの帯域拡張は品質が高い一方、AudioSRは8コアCPUで音声の長さの50倍の時間がかかります。
- **提案手法と成果：** 入力を48kHzに上げてVocos型の生成器で高音域を作り、入力の低域と滑らかにつなぎます。VCTKのLSDは8kHz入力で0.85でした。
- **対象読者：** 通話の録音や古い音源、音声合成の出力の高音域を、CPUで補いたい方向けです。

## 第1部：落合フォーマット

**技術名：** LavaSRで、2026年3月7日にarXivで公開され、Interspeech 2026に採択されました。帯域拡張（失われた高音域を生成する処理）のモデルです。

**何がすごいのか：** 1つのモデルで8〜48kHzの入力を扱い、8コアCPUで音声の長さの約190分の1の時間で処理します。AP-BWEは入出力レートの組ごとに学習し、約20分の1です。

**技術のキモ：** 入力をsinc補間で48kHzに上げ、メルスペクトログラムからVocosと同じ構成で波形を作ります。最後に周波数領域で、カットオフより下を入力、上を生成音から取り、境界を3t²−2t³の曲線でつなぎます。

**何に使えるのか：** 通話の録音の聞き取りやすさの改善や、16kHzの音声合成の出力を48kHzにする用途に使えます。

## 第2部：論文解説

### 背景

帯域拡張では、低域を条件に高域を生成する学習型が主流です。拡散モデルのAudioSRが高い品質を示しています。

### 目的

1つのモデルで8〜48kHzの入力を扱い、拡散モデルに並ぶ品質を、CPUでも音声の長さより短い時間で出すことです。

### 既存技術

| 手法 | 方式 | 論文が挙げる課題 |
|---|---|---|
| AudioSR | 拡散モデル | 反復サンプリングで処理時間が長い |
| NVSR | GANのボコーダ | 記載なし |
| AP-BWE | 振幅と位相を交互に予測するGAN | 入出力レートの組ごとに学習する |
| MS-BWE | 任意レートに対応するGAN | 多段の専用ネットワークで構成が複雑 |

### 提案技術

```mermaid
flowchart LR
  A["入力<br>8〜48kHz"] --> B["sinc補間<br>48kHz"]
  B --> C["メル特徴<br>80ビン・窓2048<br>シフト512"]
  C --> D["ConvNeXt<br>ブロック8個<br>512ch"]
  D --> E["線形層で<br>振幅と位相<br>iSTFT"]
  E --> F["リファイナ<br>低域は入力<br>高域は生成音"]
  B --> F
  F --> G["出力<br>48kHz"]
```

生成器はVocos（メル特徴から波形を作るボコーダ）と同じ構成です。従来のボコーダは入力の帯域を波形に直し、LavaSRは入力より上の帯域まで生成するように学習します。

リファイナは、生成した音の低い音域を入力の音に置き換えます。この論文で新しく提案された方法です。生成器は低域にも小さなずれを生むため、入力と生成音を重みMで混ぜます。Mはカットオフの手前で0、遷移帯で3t²−2t³、その先で1です。Linkwitz-Rileyクロスオーバーに倣い、境界で振幅が平坦になる重みです。

学習データはVCTK約44時間です。48kHzの音声を8、12、16kHzに下げ、量子化雑音を加えて入力にします。損失はSTFT損失、メル損失、敵対的損失の組み合わせです。

### 実験

論文の表1〜3にある、VCTKの評価です。LSDは小さいほど、ViSQOLとSI-SDRは大きいほど良い指標です。

| 手法 | LSD 8kHz | LSD 12kHz | LSD 16kHz | ViSQOL 8kHz | SI-SDR 8kHz (dB) |
|---|---|---|---|---|---|
| sinc補間 | 3.52 | 3.19 | 2.94 | 2.10 | 記載なし |
| AudioSR | 1.61 | 1.52 | 1.44 | 3.15 | 記載なし |
| NVSR | 1.22 | 1.20 | 1.12 | 2.97 | 14.68 |
| AP-BWE | 0.87 | 0.81 | 0.74 | 3.51 | 18.77 |
| LavaSR | 0.85 | 0.80 | 0.74 | 3.51 | 18.02 |

LSDは3条件ともAP-BWEと同じか下回り、SI-SDRはAP-BWEが上回っています。論文の表4は、リファイナの比較です。

| リファイナ | LSD |
|---|---|
| なし | 0.897 |
| 単純な遮断 | 0.865 |
| バターワース | 0.861 |
| 提案 | 0.850 |

バターワースは境界で振幅が+3dB盛り上がり、提案の重みはこれを避けます。論文の表5は、8コアCPUの速度です。

| 手法 | パラメータ | RTF |
|---|---|---|
| AudioSR | 2.58億 | 50.0 |
| NVSR | 約9,900万 | 0.2218 |
| AP-BWE | 3,000万×3 | 0.0495 |
| LavaSR | 1,500万 | 0.0053 |

論文の図2では、未学習の入力レートでも、レートが上がるほどLSDが下がっています。

## 第3部：LavaSRをCPUで動かしてみた

### 環境構築と実装

| 項目 | 内容 |
|---|---|
| PC | MacBook Pro |
| CPU / メモリ / GPU | Intel Core i5-8259U @ 2.30GHz 4コア / 16GB / 不使用 |
| OS / Python | macOS 15.7.7 / 3.11.14 |
| 主要ライブラリ | torch 2.2.2、torchaudio 2.2.2、vocos 0.1.0、librosa 0.11.0 |

```bash
# 実験コードを取得し、conda 環境に依存を入れる（公開実装 LavaSR と Vocos は git から入る）
git clone https://github.com/tatzo-lab/Research-LavaSR.git
cd Research-LavaSR/Scripts
conda create -n lavasr python=3.11 -y && conda activate lavasr
pip install -r requirements.txt

# 通常動作、実データ、速度とメモリ。結果は exp/、図と音声は ../docs/ に書き出す
PYTHONPATH=. python demo.py
PYTHONPATH=. python real_data.py
PYTHONPATH=. python benchmark.py
```

公開実装と重みはApache-2.0です。`LavaEnhance2`から2つのモデルを取り出して推論の順序を書き写し、`enhance`と出力が一致することを確認しました。

```python
from pathlib import Path

from src.dataset import band_limit, fetch_lavasr, load_slr83, resample
from src.evaluation import lsd
from src.model import LavaPipeline, lr_merge, to_model_input, to_tensor

CACHE = Path("exp/cache") # 重みと音声の置き場。自分の環境に合わせて変える

# 入力：SLR83（CC BY-SA 4.0）の女性話者 mif_02484 の1発話を、8kHz に下げる
name, x = load_slr83(CACHE, ["mif_02484"], 1)[0]
low, sr = band_limit(x, 8000)

# 重み：Hugging Face から帯域拡張器と雑音除去器の3ファイルを取得する
pipe = LavaPipeline(fetch_lavasr(CACHE), threads=1)

# 前処理：公開実装と同じく、どの入力も 16kHz にしてから 48kHz に上げる
base = to_tensor(to_model_input(low, sr)[0].numpy(), 16000, 48000)

# 生成：0〜8kHz のメル特徴 → ConvNeXt ブロック8個 → 振幅と位相 → iSTFT
pred = pipe.generate(base)
n = min(pred.shape[1], base.shape[1])

# リファイナ：4kHz より下を入力から、上を生成音から取る
y = lr_merge(pred[:, :n], base[:, :n], cutoff=4000)[0].numpy()

print(name, f"{len(x) / 48000:.2f}秒")
print("sinc補間", round(lsd(x, resample(low, sr, 48000)), 3))
print("生成音", round(lsd(x, pred[0, :n].numpy()), 3))
print("LavaSR", round(lsd(x, y), 3))

# mif_02484_00047480027 7.00秒
# sinc補間 2.81
# 生成音 1.267
# LavaSR 1.194
```

帯域拡張器は1,399万パラメータ、雑音除去器は17万パラメータです。

### 動作実験

#### 英国英語の読み上げ音声（SLR83）

OpenSLRのSLR83（CC BY-SA 4.0）は、英国とアイルランドの英語の読み上げ音声で、48kHzで録音されています。ミッドランズ方言の5話者（女性2人、男性3人）から8発話ずつ、計40発話を使いました。LSDの窓とシフトは2048と512です。「生成音」はリファイナを外した出力です。

| 入力 | sinc補間 | 生成音 | LavaSR |
|---|---|---|---|
| 8kHz | 3.022 | 1.365 | 1.309 |
| 12kHz | 2.694 | 1.318 | 1.226 |
| 16kHz | 2.348 | 1.301 | 1.170 |

LavaSRのLSDは、どの入力レートでもsinc補間の半分以下です。リファイナを入れると、生成音より0.06〜0.13下がりました。

[元の48kHz](audio/demo_original_48k.wav)、[8kHzの入力](audio/demo_input_8k.wav)、[LavaSRの出力](audio/demo_output_48k.wav)の3本です。

![SLR83の8kHz入力のスペクトログラム](images/demo_spec.png)

横軸は時間（秒）、縦軸は周波数（kHz）、色はdBで、dBのレンジは全図でそろえています。出力では、摩擦音の位置に元の音より弱い高域の成分が現れます。

#### 学習データと違う音声

学習では、sinc補間でレートを下げた音声を使っています。これと違う4種類の音声で試しました。

Hi-Fi TTS（CC BY 4.0）は高域が減衰しているため、周波数の範囲を区切ってLSDを測定しました。「電話の音質」は、SLR83の音声を8kHzに下げ、300〜3400Hzだけを残し、μ-law方式で量子化したものです。

| データ | sinc 0〜16kHz | LavaSR 0〜16kHz | sinc 0〜4kHz | LavaSR 0〜4kHz |
|---|---|---|---|---|
| SLR83 8kHz | 3.169 | 1.030 | 0.289 | 0.283 |
| Hi-Fi TTS 8kHz | 3.274 | 1.251 | 0.287 | 0.296 |
| SLR83 電話の音質 | 3.245 | 1.310 | 1.099 | 1.081 |

Hi-Fi TTSの0〜16kHzのLSDは1.251で、SLR83の1.030より大きくなりました。電話の音質に加工した音声では、4kHzより下のLSDがsinc補間と同じ水準です。リファイナが低域を入力のまま使うため、欠けた帯域が残ります。

[電話の音質に加工した入力](audio/real_phone_input_8k.wav)と[出力](audio/real_phone_output_48k.wav)です。

![電話の音質に加工した入力のスペクトログラム](images/real_phone_spec.png)

0〜8kHzを表示し、点線は0.3、3.4、4kHzです。

出力の4kHzより上に生成音が現れ、3.4〜4kHzは空のままです。

公開実装は、どの入力も16kHzに下げてから処理します。カットオフは既定で入力レートの半分です。

| 入力 | sinc補間 | 公開実装の既定 | cutoff=8kHz | 低域に元の入力 |
|---|---|---|---|---|
| 16kHz | 2.345 | 1.162 | 1.162 | 1.162 |
| 24kHz | 1.647 | 1.636 | 1.162 | 1.079 |
| 32kHz | 0.989 | 2.099 | 1.162 | 0.985 |

既定では、24kHz入力のLSDがsinc補間と同じ水準で、32kHz入力ではsinc補間の2倍を超えます。リファイナの低域に元の入力を使うと、入力レートが上がるほどLSDが下がりました。

```python
# 公開実装の修正：リファイナの低域に、16kHz に下げる前の入力を使う
low24, sr24 = band_limit(x, 24000)
base24 = to_tensor(to_model_input(low24, sr24)[0].numpy(), 16000, 48000)
pred24 = pipe.generate(base24)
anchor = to_tensor(low24, sr24, 48000) # 24kHz の入力をそのまま 48kHz に上げたもの
m = min(pred24.shape[1], anchor.shape[1])
default = lr_merge(pred24[:, :m], base24[:, :m], cutoff=12000)[0].numpy()
fixed = lr_merge(pred24[:, :m], anchor[:, :m], cutoff=12000)[0].numpy()
print("24kHz入力 既定", round(lsd(x, default), 3), "修正", round(lsd(x, fixed), 3))

# 24kHz入力 既定 1.524 修正 0.99
```

[24kHzの入力](audio/real_24k_input.wav)、[既定の出力](audio/real_24k_default.wav)、[修正後の出力](audio/real_24k_anchor.wav)です。

![24kHz入力のスペクトログラム](images/real_24k_spec.png)

点線は8kHzと12kHzです。既定の出力は、8〜12kHzの帯が空です。

実録音は、ICASSP 2024 SIG Challengeのブラインドセットからファイル名順に20本を使いました。SIGMOS（同チャレンジの品質推定器）で処理前後を採点しています。カットオフは`load_audio`の既定と同じ8kHzです。

| 条件 | NOISE | COL | SIG | OVRL |
|---|---|---|---|---|
| 原音 | 3.46 | 3.09 | 3.16 | 2.61 |
| LavaSR | 3.51 | 3.41 | 3.21 | 2.72 |
| LavaSR＋雑音除去 | 4.02 | 3.36 | 3.12 | 2.76 |

帯域拡張でCOL（音色）が、雑音除去でNOISEが上がりました。OVRLは、雑音除去なしで20本中13本、ありで11本が上がっています。

雑音除去の前後は、雑音を加えた音声で聴き比べます。Hi-Fi TTSの4発話を8秒につなぎ、計算で作ったピンク雑音をSNR 10dBで加えました。

| 条件 | NOISE | COL | SIG | OVRL |
|---|---|---|---|---|
| 雑音なし | 4.18 | 4.66 | 4.26 | 3.79 |
| 雑音入り | 1.09 | 3.06 | 2.79 | 1.69 |
| LavaSR | 1.11 | 2.76 | 2.99 | 1.53 |
| LavaSR＋雑音除去 | 4.33 | 3.98 | 3.67 | 3.21 |

雑音除去で、NOISEは1.09から4.33、OVRLは1.69から3.21に上がりました。雑音なしの音声のOVRLは3.79です。[雑音入り](audio/real_noisy_input.wav)と[出力](audio/real_noisy_output.wav)です。

![雑音を加えた音声のスペクトログラム](images/real_noisy_spec.png)

点線は8kHzです。出力では雑音が消え、8kHzより上が生成音に置き換わりました。

### メモリ

重みは帯域拡張器が56.3MBです。入力長ごとにPythonを起動し直し、ピークRSSを測定しました。

| 入力長 (s) | 帯域拡張 (MB) | 雑音除去込み (MB) |
|---|---|---|
| 0（モデル読み込み時） | 336 | 336 |
| 1 | 335 | 346 |
| 4 | 336 | 370 |
| 10 | 394 | 453 |
| 30 | 545 | 617 |
| 60 | 837 | 882 |

4秒までの帯域拡張は、モデル読み込み時のピークと同じです。

それより長い入力では、1秒あたり約8〜10MB増えました。

2回の測定の差は8MB以内です。

### 推論速度

SLR83の男性話者mim_04310の発話をつないで8kHzに下げ、長さを変えて処理しました。10秒の[入力](audio/bench_input_10s_8k.wav)と[出力](audio/bench_output_10s_48k.wav)です。

![10秒の入力と出力のスペクトログラム](images/bench_spec.png)

時間は5回の中央値で、「生成」はリサンプリングを除いた時間です。

| スレッド | 入力長 (s) | 生成 (ms) | 全体 (ms) | 雑音除去込み (ms) | 全体のRTF |
|---|---|---|---|---|---|
| 1 | 1 | 43.9 | 48.5 | 99.2 | 0.048 |
| 1 | 4 | 150.2 | 168.1 | 318.4 | 0.042 |
| 1 | 10 | 367.5 | 473.2 | 868.5 | 0.047 |
| 1 | 60 | 2660.9 | 3026.5 | 5968.2 | 0.050 |
| 4 | 4 | 55.7 | 61.6 | 189.5 | 0.015 |
| 4 | 10 | 140.3 | 165.3 | 450.6 | 0.017 |
| 4 | 60 | 1031.9 | 1169.7 | 3194.3 | 0.019 |

1スレッド、10秒の全体の時間は、同じ実行の5回で470〜488msでした。

時間をおいた3回の中央値は463〜473msで、差は2%でした。

リファイナが入力と生成音を混ぜる周波数の範囲は、入力が長いほど狭くなります。1秒の入力で1024Hz、60秒で17Hzです。

### 考察

| 考察 | 根拠 |
|---|---|
| VCTK以外の音声でも、LSDはsinc補間の半分以下になる | SLR83の8kHz入力でsinc補間3.022、LavaSR 1.309 |
| 公開実装の既定では、24kHz以上の入力で品質が下がる | LSDが16kHz入力で1.162、24kHz入力で1.636、32kHz入力で2.099 |
| 電話の音質への加工で欠けた4kHz以下の成分は、欠けたまま残る | 0〜4kHzのLSDがsinc補間1.099、LavaSR 1.081 |
| 雑音除去は録音によってOVRLを下げる | OVRLが下がった録音が20本中9本 |
| 1スレッドで録音の約20倍の速さで処理する | 10秒を473.2ms |

## まとめ

- **背景と課題：** 拡散モデルの帯域拡張は品質が高い一方、AudioSRは8コアCPUで音声の長さの50倍の時間がかかります。
- **提案手法と成果：** 入力を48kHzに上げてVocos型の生成器で高音域を作り、入力の低域と滑らかにつなぎます。VCTKのLSDは8kHz入力で0.85でした。
- **対象読者：** 通話の録音や古い音源、音声合成の出力の高音域を、CPUで補いたい方向けです。

## 参考資料

記事の音声のうち、SLR83から作ったものはCC BY-SA 4.0、Hi-Fi TTSから作ったものはCC BY 4.0で提供します。レートの変換、電話の音質への加工、雑音の追加、LavaSRによる処理を加えています。

- LavaSR: Fast and Flexible Audio Bandwidth Extension via Vocos（Interspeech 2026） https://www.isca-archive.org/interspeech_2026/sharma26c_interspeech.html
- 同論文のarXiv版（2026年3月7日） https://arxiv.org/abs/2603.07285
- 公式実装 ysharma3501/LavaSR（Apache-2.0） https://github.com/ysharma3501/LavaSR
- Vocos（2023年6月） https://arxiv.org/abs/2306.00814
- OpenSLR SLR83: Crowdsourced high-quality UK and Ireland English Dialect speech data set（CC BY-SA 4.0） https://www.openslr.org/83/
- OpenSLR SLR109: Hi-Fi Multi-Speaker English TTS Dataset（CC BY 4.0） https://www.openslr.org/109/
