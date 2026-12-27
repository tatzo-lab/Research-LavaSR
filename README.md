# Research-LavaSR

- 背景・課題：拡散モデルの帯域拡張は品質が高い一方、AudioSRは8コアCPUで音声の長さの50倍の時間がかかります。
- 手法・結果：入力を48kHzに上げてVocos型の生成器で高音域を作り、入力の低域と滑らかにつなぎます。VCTKのLSDは8kHz入力で0.85でした。
- 読者対象：通話の録音や古い音源、音声合成の出力の高音域を、CPUで補いたい方向けです。

- [調査ドキュメント](docs/LavaSR.md)

## ライセンス

| 対象 | ライセンス |
|---|---|
| コード | [Apache-2.0](LICENSE)。公開実装から書き写した部分の表示は [NOTICE](NOTICE) |
| SLR83 から作った音声（`docs/audio/` の `demo_*`、`bench_*`、`real_phone_*`、`real_24k_*`） | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。出典は [OpenSLR SLR83](https://www.openslr.org/83/)。レートの変換、電話の音質への加工、LavaSR による帯域拡張を加えた |
| Hi-Fi TTS から作った音声（`docs/audio/` の `real_noisy_*`） | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。出典は [Hi-Fi Multi-Speaker English TTS Dataset](https://www.openslr.org/109/)（Bakhturina ほか）。発話の連結、ピンク雑音の追加、LavaSR による雑音除去と帯域拡張を加えた |

素材と重みの取得元は [Scripts/README.md](Scripts/README.md) にあります。
