# homelab-llm-engine

Running a mixture-of-experts model larger than VRAM on one home GPU: every expert stays in pinned RAM, and an LRU cache
keeps the recently used ones in VRAM. Built as a custom Mojo operation for Modular MAX. A learning project; the docs are in Japanese.

VRAMより大きなMoEモデルを、自宅のGPU 1枚で動かすための実験です。
エキスパート（MoEの計算部品）は全部RAMに置き、最近使ったものだけをGPUに残します。足りないものはGPUがRAMから直接読みます。
[Modular MAX](https://docs.modular.com/max) に外付けの追加部品として作っていて、MAX本体は改造していません。学習・研究用です。

## 結果（2026-12-25）

**Gemma 4 26B-A4B（4bit、14GBのGGUF）が、12GBのGPUで動く。** エキスパート12.8GBはRAMに置き、VRAMには1層128個中76個（7.3GB）だけを置く。

| 1トークン | 書く | 短い入力を読む（30〜207トークン） | 長い入力を読む（1,411〜2,981トークン） |
|---|---|---|---|
| この実装 | **8.2ms**（8.2 / 8.2） | **2.5ms**（2.5 / 2.5） | 約0.7ms |
| llama.cpp（同じ大きさの置き場） | 8.7ms（8.7 / 8.7） | 4.4ms（4.7 / 4.1） | **約0.5ms** |

短い文章は、同じ8つを交互に2回ずつ。長い文章は3つを交互に3回。どちらも、起動して最初の文章は極端に遅いことがあるので除いた。長い入力を読むのは llama.cpp が約1.5倍速い。
答えは llama.cpp と、短い文章で99.1%、長い文章で98.4%一致（第1候補）。詳しくは [docs/gemma4.md](docs/gemma4.md)。

**gpt-oss-20b（4bit、12GBのGGUF）も動く。** 書く速さは8.2msで、llama.cpp の10.0msより速い。長い入力を読むのは約2.3倍遅い。詳しくは [docs/gpt-oss.md](docs/gpt-oss.md)。

### OLMoE（最初に作った、小さいモデル）
**下の表は、2つの改善（休むスレッドを減らす、仕事の出し方を記録して再生する）より前の測定。** 今の版は8bitで3.4〜3.6ms、16bitで13.3〜18.4ms（変更前と交互に2回ずつ。[docs/gemma4.md](docs/gemma4.md)）。llama.cpp とは測り直していない。


RTX 4070 12GB、i7-13700F、RAM 31GB。モデルは OLMoE-1B-7B-0924-Instruct（16bit、約14GB）。
他の計算とチャット用の埋め込みモデルを動かしたまま測っています。PCの混み具合で、同じものでも2割ほど変わります。

| | 1トークン | 備考 |
|---|---|---|
| **8bitの重み、全部GPU（1層64個）** | **平均4.8ms**（毎秒約210） | 同じ8問、各200トークン、3回の平均（4.3〜5.1）。注意機構と最後の出力も8bit |
| **GPU＋置き場（16bit、1層64個中37個）** | **平均17.9ms**（毎秒約56） | 中央値14.6、95%点36.9。記録した文章の1,600トークン。注意機構を直した後の1回は14.8ms |
| 　うち計算だけ | 約7.5ms | 全部がGPUにあるとき。転送と重ねる前に、ランダムな重みで測定 |
| CPUだけ（transformers） | 約70ms | `tests/make_traces.py` で記録したとき。速度重視のソフトではない |

8bitにすると、エキスパートは全部で約6.4GBになり、VRAMに収まります。このモデルでは置き場の出番がなくなり、置き場は8bitでも入らない大きなモデルのためのものになります。

### llama.cpp との比較（16bitどうし）
**同じ仕組みは llama.cpp にもすでにあり（`--moe-cache-mib`）、この実装より約1.2倍速いです。** 実用には llama.cpp を勧めます。

| | 1トークン（平均） | 各回 | 入力の処理（1トークン） | ヒット率 | 増えたVRAM |
|---|---|---|---|---|---|
| **llama.cpp、置き場あり** | **15.2ms** | 15.2 / 15.1 | 約8ms | 87.8% | 8,437MiB |
| **この実装** | **18.3ms** | 18.3 / 18.2 | 約17ms | 86.4% | 約8.3GB（別の回に測定） |
| llama.cpp、9層分をGPUに固定 | 45.5ms | 41.8 / 49.2 | 約7ms | – | 8,235MiB |
| llama.cpp、エキスパートは全部CPU | 93.4ms | 1回だけ | 14ms | – | 1,339MiB |
| llama.cpp、全部CPU | 130.3ms | 1回だけ | 24ms | – | 159MiB |

- 同じ8問、各200トークン。llama.cpp は build 13597（cbaade73f）。CPUは8スレッド。
- 上の2行は交互に測った。下の3行は、それより前の回の測定（このとき llama.cpp の置き場ありは15.2ms、この実装は改善前で30.8ms）。
- この実装は、計算を直し、転送を直し、2つを重ねて、30.8ms → 25.4ms → 20.1ms → 18.3msになった（[docs/speed.md](docs/speed.md)）。
- 重みの形式が違う（この実装はbf16、llama.cpp は公式のf16。大きさは同じ）。
- 別の計算がCPUを使っている中で測ったので、CPUを使う下の3行は特に遅めに出ている可能性がある。

### llama.cpp との比較（8bitどうし、全部GPU）
**llama.cpp が約1.3倍速いです。**

| | 1トークン（平均） | 各回 | 入力の処理（1トークン） | 増えたVRAM |
|---|---|---|---|---|
| **llama.cpp、全部8bit（Q8_0）** | **3.7ms** | 4.0 / 3.6 / 3.4 | 0.4〜3.8ms | 7,253MiB |
| **この実装**、全部8bit | **4.8ms** | 4.3 / 5.1 / 4.9 | 約1.8ms | 約7.1GB（計算） |
| この実装、エキスパートだけ8bit（ほかはbf16） | 5.4ms | 4.9 / 6.0 / 5.2 | 1.7〜2.9ms | 約7.4GB（別の回に測定） |

- 同じ8問、各200トークン。3つを交互に3回ずつ。PCが混んでいて、回ごとのぶれが大きい。
- 直す前は6.5ms対3.4msで約1.9倍だった。改善の順番と内訳は [docs/speed.md](docs/speed.md)。
- 単語を埋め込む表は、この実装ではどちらも16bitのまま（読む量が少なく、速さに影響しない）。

**出力の正しさ**（8つの文章、2,107トークン。32bitで計算した元のモデルが正解）

| | 誤差 | 第1候補の一致 |
|---|---|---|
| 元の実装（16bit） | 2.58% | 98.10% |
| MAX、置き場なし（一括 / 1トークンずつ） | 2.56% / 2.61% | 98.15% / 98.01% |
| MAX、置き場あり（16bit） | 2.59% | 98.05% |
| MAX、エキスパートだけ8bit | 2.88% | 97.53% |
| MAX、全部8bit | 2.91% | 97.82% |

**置き場の数とヒット率**（記録からの計算。37個は実機でも86.8%）

| 1層の個数 | VRAM | ランダム | 固定配置 | 最近使った順（LRU） | 理論上の上限 |
|---|---|---|---|---|---|
| 8 | 1.6GB | 12.5% | 19.1% | 40.0% | 40.0% |
| 16 | 3.2GB | 25.0% | 35.8% | 56.9% | 72.0% |
| 24 | 4.8GB | 37.5% | 49.5% | 70.9% | 84.5% |
| 32 | 6.4GB | 50.0% | 61.8% | 81.6% | 91.4% |
| **37** | **7.4GB** | 57.8% | 68.6% | **86.8%** | 94.2% |
| 48 | 9.7GB | 75.0% | 82.8% | 94.6% | 98.0% |

**メモリ**: GPU全体で、16bitは最大10.2GB、8bitは9.3GB（どちらもチャットの1.9GBを含む）。RAMの固定分は、16bitが約13GB、8bitが約6.4GB。

### 今の制限
- 入力と出力を合わせて、OLMoEは512トークン、Gemma 4とgpt-ossは2,048トークンまで（`chat.py` では4,096）。同時に扱える会話は1つ。
- 入力は、Gemma 4とgpt-ossは512トークンずつ、OLMoEは64トークンずつ処理する。置き場に入りきらないエキスパートは、入れ替えながら分けて計算する。
- 起動時の重みの読み込みに70〜170秒（HDD）。起動後の最初の入力は4〜10秒かかった（原因は未調査）。
- 動くのはOLMoE、Gemma 4 26B-A4B、gpt-oss-20bだけ。Gemma 4は文章だけで、画像は扱えない。

## 構成

| 場所 | 内容 |
|---|---|
| `run.sh` | MAXのコンテナで実行する（窓口のほかはネットワークなし、メモリ上限18GB、チャットは止めない） |
| **`engine/`** | **エンジン本体** |
| 　`chat.py` | ターミナルで会話する |
| 　`server.py` | OpenAI互換の窓口 |
| 　`generate.py` | 渡した文章に答え、速さを表示する |
| 　`engine.py` | どのモデルにも共通の部分。1回分の計算を実行し、文章を書き、置き場の成績を数える |
| 　`models/olmoe.py` | OLMoEの大きさ、計算の順番、重みの読み込み。重みの取得は `download_olmoe.sh` |
| 　`models/gemma4.py`、`models/gpt_oss.py` | 同じくGemma 4とgpt-oss。層の組み立てはMAXのモデル集から借りる |
| 　`borrowed.py`、`tokenizer.py` | その2つに共通の部分（GGUFファイル1つから組み立てる）と、文字とトークンの変換 |
| 　`modules.py` | MAXのモデル集のモデルに差し込む、自作の部品（エキスパートの置き場、4bitの掛け算など） |
| 　`layers.py` | モデルによらない計算の部品 |
| 　`cache.py` | 置き場の状態の並び方と、GPUから読めるRAMの確保 |
| 　`weights.py`、`gguf.py`、`bf16.py` | 重みを読む、8bitに丸める、16bitの形式を変換する |
| 　`gpu/` | GPUで動く処理（Mojo）。**置き場の本体** `lookup.mojo`（探す・運ぶ）と `experts.mojo`（運びながら計算する）、掛け算 `product.mojo`、エキスパート以外の行列 `linear.mojo`、注意機構 `attention.mojo` |
| `support/` | 検証と測定で共通に使う部品（答えの比べ方、llama.cpp の起動、置き場だけを動かす版、手書きで組み立てたGemma 4） |
| `tests/` | 答えが正しいかの検証。`make_traces.py` と `make_reference.py` は正解データを作る |
| `benchmarks/` | 速さの測定と、llama.cpp との比較。`chat/` は実用のチャット用モデルどうしの比較 |
| `research/` | 作る前の調べもの。エンジンからは使っていない |
| 　`hit_rate/` | 置き場の数とヒット率 |
| 　`compute/`、`transfer/` | 計算と転送の、やり方ごとの速さ |
| 　`fewer_bits/` | 重みを8bitや4bitにしたときの正確さと速さ |
| 　`cpu_and_gpu/` | CPUとGPUを同時に働かせる |
| 　`guessing_ahead/` | 予想して先に進める |
| `docs/` | 分かったことの記録（下の表） |
| `data/` | 重み、記録、正解データ。Gitに含めない（下の手順で作り直せる） |

| 文書 | 内容 |
|---|---|
| [next.md](docs/next.md) | 次の候補 |
| [gemma4.md](docs/gemma4.md) | Gemma 4を動かした記録と、llama.cpp との比較 |
| [gpt-oss.md](docs/gpt-oss.md) | 2つ目のモデル、gpt-oss-20bを動かした記録 |
| [speed.md](docs/speed.md) | エンジンを速くした記録 |
| [experiments.md](docs/experiments.md) | 圧縮、CPUとの分担、予想を試した結果 |
| [llama-cpp.md](docs/llama-cpp.md) | llama.cpp との比較と設定 |
| [chat-models.md](docs/chat-models.md) | チャット用モデルの比較 |
| [mojo-max.md](docs/mojo-max.md) | MojoとMAXの調査と、この実装の方針 |
| [mojo-max-features.md](docs/mojo-max-features.md) | 使えそうなMojoとMAXの機能の一覧と優先順位 |
| [max-model.md](docs/max-model.md) | MAXのモデルの定義に自作の部品を入れる試験と、エンジンを移した記録 |
| [max.md](docs/max.md) | 測定の注意と、MAXについて分かったこと |

`.max-cache/`（コンパイル結果）もGitに含めません。

## 使い方

必要なもの: Docker、NVIDIA GPU、`modular/max-nvidia-full:26.8.0` イメージ、[uv](https://docs.astral.sh/uv/)、空きディスク約25GB。

文章の生成:

```bash
./run.sh engine/generate.py data/models/olmoe 8 "Explain why leaves change color in autumn."
```

`8` は重みのビット数です。`16` にすると、元の重みと置き場を使います。

答えを見ながら会話を続けるには、`chat.py` を使います（`/new` で新しい会話、`/bye` で終わる、答えの途中の Ctrl+C で止める）:

```bash
MEM=20g MODELS=フォルダ ./run.sh engine/chat.py /models/gpt-oss-20b-MXFP4.gguf
```

Gemma 4のGGUFや、OLMoEのフォルダ（`data/models/olmoe`）でも同じです。会話はGemma 4とgpt-ossで4,096トークンまでで、入りきらなくなると古いやり取りから忘れます。いつも最有力の言葉を選ぶので、同じ会話には同じ答えが返ります。

文章をいくつか並べると、1つの会話になります（前の答えを受けて、次の文章を送る）。2つ目からは新しい部分だけを読むので、すぐに答え始めます。

Gemma 4の場合は、GGUFのあるフォルダを `MODELS` で渡します（RAMの空きが約15GB、VRAMの空きが約10GB必要）:

```bash
MODELS=フォルダ ./run.sh engine/generate.py /models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf 4 "日本の四季を紹介してください。"
```

gpt-oss-20bも同じで、ファイル名を `gpt-oss-20b-MXFP4.gguf` に変えます（VRAMの空きが約11GB必要）。

OpenAI互換の窓口（OpenAIのAPI向けに作られたプログラムから使う）:

```bash
SERVE=8090 MEM=20g MODELS=フォルダ ./run.sh engine/server.py /models/gpt-oss-20b-MXFP4.gguf
```

- 接続先は `http://127.0.0.1:8090/v1`。このPCの中からだけ使えます。環境変数 `ENGINE_API_KEY` を付けて起動すると、その鍵が必要になります。
- 使えるのは `/v1/models` と `/v1/chat/completions`（まとめて返す、少しずつ返す）。`max_tokens`、`stop`、`temperature`、`top_p`、`seed` に対応しています。`temperature` を指定しないと、いつも最有力の言葉を選びます。同じ `seed` でも、覚えている会話が違うと計算の丸めが変わり、答えが変わることがあります。
- gpt-ossの考えは、答えと分けて `reasoning_content` に入れます。
- 画像、道具の呼び出し（tools）には未対応です。質問は1つずつ順番に答え、覚えている会話も1つだけです。

OLMoEを最初から準備する場合:

```bash
uv sync
```
```bash
engine/models/download_olmoe.sh
```
```bash
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 .venv/bin/python tests/make_traces.py data/models/olmoe data/traces 200 6
```
```bash
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 .venv/bin/python tests/make_reference.py data/models/olmoe data/traces data/reference
```

検証と測定:

| コマンド | 確かめること | 目安 |
|---|---|---|
| `.venv/bin/python research/hit_rate/simulate.py data/traces` | 置き場の数ごとのヒット率 | 12秒 |
| `./run.sh tests/cache.py traces`（`edge`、`full` も） | 探す・運ぶ処理が全バイト正しいか | 各1分以内 |
| `./run.sh benchmarks/cache.py` | 転送の速度 | 1分 |
| `./run.sh tests/olmoe_standard.py data/models/olmoe data/reference` | 置き場なしのモデルが元と一致するか | 1〜3分 |
| `./run.sh tests/olmoe.py data/models/olmoe data/reference data/traces 8`（`16`、`8/16` も） | 全体が元と一致するか、速度 | 3〜6分 |
| `./run.sh tests/small_cache.py data/models/olmoe data/reference` | 8bitの重みを置き場で運んでも、答えが1ビットも変わらないか（最初の3層） | 1〜2分 |
| `./run.sh research/compute/parts.py data/models/olmoe grouped gemv route attention` | 計算の部分ごとの時間 | 3分 |
| `./run.sh research/transfer/transfer.py` | 同時に読む組の数ごとの転送の速さ | 1〜2分 |
| `CPUS=9 ./run.sh research/cpu_and_gpu/round_trip.py 6` | CPUとGPUのやり取りの待ちと、同時に進むか | 1分 |
| `.venv/bin/python research/guessing_ahead/what_if.py data/models/olmoe data/reference data/traces` | 単語とエキスパートの予想がどれだけ当たるか | 1〜2分 |
| `.venv/bin/python research/fewer_bits/accuracy.py data/models/olmoe data/reference` | 圧縮した重みで答えがどれだけ変わるか | 約8分（HDD） |
| `./run.sh research/fewer_bits/speed.py` | 圧縮した重みの計算の速さ | 1〜3分 |
| `./run.sh benchmarks/breakdown.py data/models/olmoe` | 8bit版の時間の内訳 | 初回6分（ほとんどコンパイル） |
| `./run.sh tests/attention.py data/models/olmoe` | 注意機構と8bitの計算が正しいか、注意機構だけの速さ | 2〜3分 |
| `./run.sh benchmarks/rest_bits.py data/models/olmoe data/reference` | 注意機構なども8bitにした効果 | 2〜4分 |
| `MODELS=フォルダ ./run.sh tests/gemma4_experts.py /models/Gemma4のGGUF check`（`time` も） | 4bitのエキスパートの計算と運搬が正しいか、30層分の速さ | 各1〜2分 |
| `.venv/bin/python tests/make_gguf_reference.py Gemma4のGGUF data/gemma4/reference.json` | （準備）llama.cpp の答えを記録する | 2〜3分 |
| `MODELS=フォルダ ./run.sh tests/gguf_model.py /models/Gemma4のGGUF data/gemma4/reference.json` | Gemma 4の答えが llama.cpp と一致するか | 4分 |
| `.venv/bin/python tests/make_gguf_reference.py Gemma4のGGUF data/gemma4/reference_long.json 64 long` | （準備）同じく、789〜2,981トークンの5つの文章。上の試験で使うときは、最後に置き場の数72を付ける | 2〜3分 |
| `MODELS=フォルダ ./run.sh tests/gpt_oss_parts.py /models/gpt-ossのGGUF` | gpt-ossだけの計算（エキスパートと注意機構）が正しいか | 1分 |
| `MODELS=フォルダ ./run.sh tests/reuse.py /models/GGUF data/gpt_oss/reference_long.json 23`（Gemma 4は `data/gemma4/…` と72） | 会話の新しい部分だけを読んでも答えが同じか、縮んだ時間 | 1〜2分 |
| `uvx --with openai python tests/server.py 8090 鍵`（窓口を起動しておく） | OpenAIのライブラリから窓口を正しく使えるか | 1分 |
| `MODELS=フォルダ ./run.sh benchmarks/reading.py /models/gpt-ossのGGUF data/gpt_oss/reference_long.json parts`（`copies`、`whole` も） | gpt-ossで長い入力を読む時間の内訳 | 各1〜2分 |
| `MODELS=フォルダ ./run.sh benchmarks/gemma4_breakdown.py /models/Gemma4のGGUF` | Gemma 4の時間の内訳 | 4分（ほとんどコンパイル） |
| `MODELS=フォルダ ./run.sh benchmarks/replay.py /models/Gemma4のGGUF data/gemma4/reference.json` | 仕事を記録して再生する効果と、答えが同じか | 4分 |
| `.venv/bin/python benchmarks/against_llama.py Gemma4のGGUF 3` | Gemma 4の速さを llama.cpp と比べる（長い入力は、後ろに `64 data/gemma4/reference_long.json`） | 15〜30分 |
| `.venv/bin/python benchmarks/llama_cpp.py GGUFファイル` | llama.cpp との速度の比較（16bit） | 約30分 |
| `.venv/bin/python benchmarks/llama_cpp.py Q8のGGUF エキスパートだけQ8のGGUF --only ours-8,llama-gpu,ours-8e,llama-gpu@1 --rounds 3` | 同じく8bit | 約15分 |

`make_gguf_reference.py`、`gguf_model.py`、`replay.py`、`against_llama.py` は、gpt-ossのGGUFと `data/gpt_oss/` を渡せば、gpt-ossでも同じように使えます（長い文章の置き場は23個）。

比較には、公式の [allenai/OLMoE-1B-7B-0924-Instruct-GGUF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF) のf16版（約14GB）と、
`ghcr.io/mostlygeek/llama-swap:cuda` イメージが必要です（版はスクリプトに固定してあります。Docker以外で動かすときは、環境変数 `LLAMA_CONTAINER` にコマンドを書きます）。

エンジンと比較はVRAMを約7.5〜8.5GB使うので、他のGPUの検証と同時に動かさないでください。

## ライセンスと参考にしたもの
このリポジトリのコードは [Apache License 2.0 with LLVM Exceptions](LICENSE) です。

- `engine/gpu/lookup.mojo` は、modular/modular の `max/kernels/src/kv_cache/hisparse.mojo`（Copyright (c) 2026, Modular Inc.、同じライセンス）の設計を参考に書いたものです。計算の部分（`engine/gpu/product.mojo`）は、同じく `linalg/grouped_gemv.mojo` を参考にしています。
- `engine/tokenizer.py` のGPT-4oの単語の分け方（正規表現）は、OpenAIの [tiktoken](https://github.com/openai/tiktoken)（MIT License、Copyright (c) 2022 OpenAI, Shantanu Jain）のものです。
- MAX本体とモデルは含みません。それぞれのライセンスに従って、各自で入手してください。
- 個人の実験であり、Modularの製品ではなく、Modularの承認や検証を受けたものでもありません。
