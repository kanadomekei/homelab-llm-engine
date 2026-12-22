# homelab-llm-engine

Running a mixture-of-experts model larger than VRAM on one home GPU: every expert stays in pinned RAM, and an LRU cache
keeps the recently used ones in VRAM. Built as a custom Mojo operation for Modular MAX. A learning project; the docs are in Japanese.

VRAMより大きなMoEモデルを、自宅のGPU 1枚で動かすための実験です。
エキスパート（MoEの計算部品）は全部RAMに置き、最近使ったものだけをGPUに残します。足りないものはGPUがRAMから直接読みます。
[Modular MAX](https://docs.modular.com/max) に外付けの追加部品として作っていて、MAX本体は改造していません。学習・研究用です。

## 結果（2026-12-23）

RTX 4070 12GB、i7-13700F、RAM 31GB。モデルは OLMoE-1B-7B-0924-Instruct（16bit、約14GB）。
他の計算とチャット用のモデルを動かしたまま測っています。

| | 1トークン | 備考 |
|---|---|---|
| **GPU＋置き場（1層64個中37個）** | **平均29.6ms**（毎秒約34） | 中央値26.0、95%点55.7。1,600トークン |
| 　うち計算だけ | 約15ms | 全部がGPUにあるとき。別に測定 |
| CPUだけ（transformers） | 約70ms | 段階0の記録時。速度重視のソフトではない |

llama.cpp とは未比較です。

**出力の正しさ**（8つの文章、2,107トークン。32bitで計算した元のモデルが正解）

| | 誤差 | 第1候補の一致 |
|---|---|---|
| 元の実装（16bit） | 2.58% | 98.10% |
| MAX、置き場なし（一括 / 1トークンずつ） | 2.56% / 2.61% | 98.15% / 98.01% |
| MAX、置き場あり | 2.59% | 98.05% |

**置き場の数とヒット率**（段階0の記録からの計算。37個は実機でも86.8%）

| 1層の個数 | VRAM | ランダム | 固定配置 | 最近使った順（LRU） | 理論上の上限 |
|---|---|---|---|---|---|
| 8 | 1.6GB | 12.5% | 19.1% | 40.0% | 40.0% |
| 16 | 3.2GB | 25.0% | 35.8% | 56.9% | 72.0% |
| 24 | 4.8GB | 37.5% | 49.5% | 70.9% | 84.5% |
| 32 | 6.4GB | 50.0% | 61.8% | 81.6% | 91.4% |
| **37** | **7.4GB** | 57.8% | 68.6% | **86.8%** | 94.2% |
| 48 | 9.7GB | 75.0% | 82.8% | 94.6% | 98.0% |

**メモリ**: GPU全体で最大10.2GB（チャットの1.9GBを含む）。RAMは固定分だけで約13GB。

### 今の制限
- 入力と出力を合わせて512トークンまで。同時に扱える会話は1つ。
- 入力は4トークンずつ処理する（一度に必要なエキスパートが37個を超えないように）。
- 起動時の重みの読み込みに70〜170秒（HDD）。起動後の最初の入力は4〜10秒かかった（原因は未調査）。
- OLMoE専用。8問・OLMoEだけの結果なので、他のモデルに当てはまるとは限らない。

## 構成

| 場所 | 内容 |
|---|---|
| `run.sh` | MAXのコンテナで実行する（ネットワークなし、メモリ上限18GB、チャットは止めない） |
| `stage0/` | どのエキスパートが選ばれるかを記録し、ヒット率を計算する |
| `stage1/kernels/expert_cache.mojo` | **置き場の本体**（Mojo）。探す・運ぶ・置き場から直接計算する |
| `stage1/` | 本体のPython側（`cache.py`）、検証、転送の速度測定 |
| `stage2/` | OLMoEをMAXのグラフで書いたもの（`olmoe.py`）、正解データの作成、検証 |
| `stage3/` | 置き場を組み込んだ全体（`engine.py`）、検証と速度測定、文章の生成 |
| `NOTES.md` | 次の候補、測定の注意、MAXについて分かったこと |

`models/`、`stage0/traces/`、`stage2/ref/`、`.max-cache/`（コンパイル結果）はGitに含めません。どれも下の手順で作り直せます。

## 使い方

必要なもの: Docker、NVIDIA GPU、`modular/max-nvidia-full:26.8.0` イメージ、[uv](https://docs.astral.sh/uv/)、空きディスク約25GB。

文章の生成:

```bash
./run.sh stage3/generate.py models/olmoe "Explain why leaves change color in autumn."
```

最初から準備する場合:

```bash
uv sync
```
```bash
stage0/download.sh
```
```bash
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 .venv/bin/python stage0/record.py models/olmoe stage0/traces 200 6
```
```bash
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 .venv/bin/python stage2/reference.py models/olmoe stage0/traces stage2/ref
```

検証と測定:

| コマンド | 確かめること | 目安 |
|---|---|---|
| `.venv/bin/python stage0/simulate.py stage0/traces` | 置き場の数ごとのヒット率 | 12秒 |
| `./run.sh stage1/verify.py traces`（`edge`、`full` も） | 探す・運ぶ処理が全バイト正しいか | 各1分以内 |
| `./run.sh stage1/bench.py` | 転送の速度 | 1分 |
| `./run.sh stage2/verify.py models/olmoe stage2/ref` | 置き場なしのモデルが元と一致するか | 1〜3分 |
| `./run.sh stage3/verify.py models/olmoe stage2/ref stage0/traces` | 置き場ありの全体が元と一致するか、速度 | 4〜6分 |

段階3はVRAMを約8.5GB使うので、他のGPUの検証と同時に動かさないでください。

## ライセンスと参考にしたもの
このリポジトリのコードは [Apache License 2.0 with LLVM Exceptions](LICENSE) です。

- `stage1/kernels/expert_cache.mojo` は、modular/modular の `max/kernels/src/kv_cache/hisparse.mojo`（Copyright (c) 2026, Modular Inc.、同じライセンス）の設計を参考に書いたものです。
- MAX本体とモデルは含みません。それぞれのライセンスに従って、各自で入手してください。
- 個人の実験であり、Modularの製品ではなく、Modularの承認や検証を受けたものでもありません。
