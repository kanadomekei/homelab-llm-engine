# homelab-llm-engine

Running a mixture-of-experts model larger than VRAM on one home GPU: every expert stays in pinned RAM, and an LRU cache
keeps the recently used ones in VRAM. The models come from Modular MAX's own library, the engine and the GPU's work are written in Mojo, and an
OpenAI-compatible server makes it usable. Python only prepares a model, once. With the three models below it is faster than llama.cpp at the same VRAM. A learning project; the docs are in Japanese.

VRAMより大きなMoEモデルを、自宅のGPU 1枚で動かすエンジンです。
エキスパート（MoEの計算部品）は全部RAMに置き、最近使ったものだけをGPUに残します。足りないものはGPUがRAMから直接読みます。
モデルの組み立ては [Modular MAX](https://docs.modular.com/max) から借り、エンジンとGPUの処理はMojoで書いています。Pythonは、モデルを最初に1回準備するときだけ使います。MAX本体は改造していません。学習・研究用です。

## 結果（2026-12-25）

**Qwen3.6-35B-A3B、gpt-oss-20b、Gemma 4 26B-A4Bでは、同じVRAMの量で llama.cpp より速い。** 答えも llama.cpp と一致する。

| RTX 4070 12GB、文脈32,768、Qwen3.6-35B-A3B（20.5GB） | 自作 | llama.cpp | [Strata](https://github.com/Niko1221/Strata) |
|---|---|---|---|
| 書く、1トークン | **10.9〜12.0ms** | 11.3〜13.2ms | 14.1〜34.0ms |
| 約1,500トークンを読む | **0.65秒** | 1.0秒 | 0.94秒 |
| 約12,000トークンを読む | **4.3秒** | 6.5秒 | 5.5秒 |
| 約30,000トークンを読む | **12.2秒** | 17.2秒 | 14.5秒 |
| 会話の続きに答え始める | **0.13秒** | 0.23秒 | 1.8秒 |

| 同じ条件 | gpt-oss-20b: 自作 | llama.cpp | Gemma 4 26B-A4B: 自作 | llama.cpp |
|---|---|---|---|---|
| 書く、1トークン | **8.0〜9.9ms** | 9.8〜11.4ms | **7.4〜9.2ms** | 9.8〜12.1ms |
| 約1,500トークンを読む | **0.30秒** | 0.42秒 | **0.36秒** | 0.82秒 |
| 約12,000トークンを読む | **2.7秒** | 3.0秒 | **3.3秒** | 4.8秒 |
| 約31,000トークンを読む | 8.1秒 | 8.1秒 | **9.0秒** | 14.1秒 |
| 会話の続きに答え始める | **0.10秒** | 0.18秒 | **0.13秒** | 0.33秒 |

- 自分のVRAMは10,900MiBまで（Strataは10,980MiB）。交互に2回ずつ起動して測った。Strataが勧める、先読みの層が付いた別のファイルは試していない。条件と細かい数字は [docs/comparison.md](docs/comparison.md)。
- コーディングツールの OpenCode から使い、プログラムの誤りを直す、仕様書から作る、機能を足す仕事ができた（[結果](docs/comparison.md)）。
- 普段の実行はMojoとMAXだけで、Pythonは要らない。起動は約7〜18秒。上の表はPythonで書いた前の版の数字だが、読む速さと書く速さは同じ（[docs/mojo-only.md](docs/mojo-only.md)）。
- MojoとMAXの特徴をどう活かしているかは [docs/design.md](docs/design.md)。

### 今の制限
**この3つのモデル以外には、llama.cpp を勧めます。**
- 動くのは、Qwen3.6-35B-A3B、gpt-oss-20b、Gemma 4 26B-A4B、OLMoEの4つだけ。扱えるのは文章だけで、画像は扱えない。
- NVIDIAのGPUだけ。試したのはRTX 4070だけ。
- 質問には1つずつ順番に答える。
- 起動は、gpt-ossが約7秒、Gemma 4が約9秒、Qwen3.6が約17秒（llama.cpp は3〜18秒）。モデルを初めて使うときは、準備に数分かかり、ディスクを1.3〜2.1GB使う。
- エキスパートを全部RAMに固定するので、RAMを13〜17GB、Qwen3.6では約20GB使う。

## 構成

| 場所 | 内容 |
|---|---|
| **`llm`** | **普段使う命令。** 会話、窓口、準備。必要ならエンジンのコンパイルとモデルの準備も自動で行う |
| `run.sh` | 検証と測定、Python版を、MAXのコンテナで実行する（窓口のほかはネットワークなし、メモリ上限はモデルの大きさに合わせて18GB以上、チャットは止めない） |
| **`engine/`** | **エンジン本体** |
| 　**`cpu/`** | **普段の実行の全部（Mojo）。** 下の表 |
| 　`gpu/` | GPUで動く処理（Mojo）。下の表 |
| 　`prepare.py` | モデルを1回だけ準備する。設計図と重みを、`cpu/` が読む形で保存する |
| | **ここから下はPython。** モデルの組み立て（準備で使う）と、Mojoに移す前の実行部分（検査の見本として残している） |
| 　`chat.py` | ターミナルで会話する |
| 　`server.py` | OpenAI互換の窓口 |
| 　`generate.py` | 渡した文章に答え、速さを表示する |
| 　`engine.py` | どのモデルにも共通の部分。1回分の計算を実行し、文章を書き、置き場の成績を数える |
| 　`models/olmoe.py` | OLMoEの大きさ、計算の順番、重みの読み込み。重みの取得は `download_olmoe.sh` |
| 　`models/gemma4.py`、`models/gpt_oss.py` | 同じくGemma 4とgpt-oss。層の組み立てはMAXのモデル集から借りる |
| 　`models/qwen36.py` | 同じくQwen3.6。設計図がないので、層の組み立ても自分で書いた |
| 　`borrowed.py`、`tokenizer.py` | その3つに共通の部分（GGUFファイル1つから組み立てる）と、文字とトークンの変換 |
| 　`modules.py` | MAXのモデル集のモデルに差し込む、自作の部品（エキスパートの置き場、4bitの掛け算など） |
| 　`layers.py` | モデルによらない計算の部品 |
| 　`room.py` | 空いているVRAMから置けるエキスパートの数を、空いているRAMから離れている会話の量を決める |
| 　`conversations.py` | 会話を覚え、前に読んだ分を使い回す。離れている会話はRAMに置く |
| 　`answers.py` | モデルが書いたものを、考え、答え、道具の呼び出しに分ける |
| 　`sampling.py`、`forms.py` | 次の言葉を確率で選ぶ、決まった形（JSON）に合う言葉だけを選ぶ |
| 　`cache.py` | 置き場の状態の並び方と、GPUから読めるRAMの確保 |
| 　`weights.py`、`gguf.py`、`bf16.py` | 重みを読む、8bitに丸める、16bitの形式を変換する |
| `support/` | 検証と測定で共通に使う部品（答えの比べ方、llama.cpp の起動、置き場だけを動かす版、手書きで組み立てたGemma 4、NumPyだけで書いたQwen3.6） |
| `tests/` | 答えが正しいかの検証。`make_traces.py` と `make_reference.py` は正解データを作る。`cpu/` は、MojoのエンジンがPythonの版と同じ答えを出すかの検証 |
| `benchmarks/` | 速さの測定と、llama.cpp との比較。`chat/` は実用のチャット用モデルどうしの比較 |
| `research/` | 作る前の調べもの。エンジンからは使っていない |
| 　`hit_rate/` | 置き場の数とヒット率 |
| 　`compute/`、`transfer/` | 計算と転送の、やり方ごとの速さ |
| 　`fewer_bits/` | 重みを8bitや4bitにしたときの正確さと速さ |
| 　`cpu_and_gpu/` | CPUとGPUを同時に働かせる |
| 　`guessing_ahead/` | 予想して先に進める |
| 　`mojo_only/` | 保存した設計図を、PythonなしでMojoから動かす |
| `docs/` | 分かったことの記録（下の表） |
| `data/` | 重み、記録、正解データ、準備したモデル（`prepared/`）、コンパイルしたエンジン（`bin/`）。Gitに含めない（下の手順で作り直せる） |

| `engine/cpu/` | 内容 |
|---|---|
| `main.mojo` | 命令の入り口（会話、窓口、1回だけ答える） |
| `engine.mojo` | **エンジンの本体**。1回分の計算、記録と再生、GGUFからエキスパートをRAMに置く |
| `conversations.mojo` | 会話を覚え、前に読んだ分を使い回す |
| `max_c.mojo`、`model.mojo`、`weights.mojo` | MAXをC言語用の入口から呼ぶ、準備したモデルを読む、重みを並べ替える |
| `tokenizer.mojo`、`letters.mojo` | 文字とトークンの変換、単語の分け方とUnicodeの正規化 |
| `template.mojo` | モデルに付いてくる会話の形（Jinja）を実行する |
| `readers.mojo`、`answering.mojo` | 考え、答え、道具の呼び出しに分ける、1つの答えを書き進める |
| `picking.mojo`、`forms.mojo` | 次の言葉を選ぶ、決まった形（JSON）に合う言葉だけを選ぶ |
| `server.mojo`、`requests.mojo`、`json.mojo` | OpenAI互換の窓口、依頼の確認、JSON |
| `chat.mojo`、`terminal.mojo` | ターミナルの会話、行の入力 |
| `system.mojo` | ファイル、空いているRAMとVRAM |

| `engine/gpu/` | 内容 |
|---|---|
| `lookup.mojo`、`state.mojo` | **置き場の本体**。エキスパートを探し、RAMから運ぶ |
| `experts.mojo` | エキスパートを運びながら計算する |
| `tiles.mojo`、`attention_tiles.mojo` | 行列専用の回路（Tensor Core）で、たくさんのトークンをまとめて計算する |
| `product.mojo`、`linear.mojo`、`dense.mojo` | 1トークンの掛け算、エキスパート以外の行列、普通のMLP |
| `attention.mojo`、`turn.mojo` | 注意機構と、その前の準備 |
| `delta.mojo` | 線形の注意機構（Qwen3.6） |
| `join.mojo`、`numbers.mojo` | エキスパートの答えの足し合わせ、活性化と丸め |

| 文書 | 内容 |
|---|---|
| [comparison.md](docs/comparison.md) | **llama.cpp、Strataとの比較** |
| [design.md](docs/design.md) | **設計。MojoとMAXをどう活かしているか** |
| [next.md](docs/next.md) | 次の候補 |
| [gemma4.md](docs/gemma4.md) | Gemma 4を動かした記録と、llama.cpp との比較 |
| [gpt-oss.md](docs/gpt-oss.md) | 2つ目のモデル、gpt-oss-20bを動かした記録 |
| [qwen36.md](docs/qwen36.md) | 3つ目の会話用モデル、Qwen3.6-35B-A3Bを動かした記録 |
| [speed.md](docs/speed.md) | エンジンを速くした記録 |
| [experiments.md](docs/experiments.md) | 圧縮、CPUとの分担、予想を試した結果 |
| [olmoe.md](docs/olmoe.md) | 最初に作ったモデル、OLMoEの記録と準備 |
| [llama-cpp.md](docs/llama-cpp.md) | llama.cpp の置き場の設定と、OLMoEのときの比較 |
| [chat-models.md](docs/chat-models.md) | チャット用モデルの比較 |
| [mojo-max.md](docs/mojo-max.md) | MojoとMAXの調査と、この実装の方針 |
| [mojo-max-features.md](docs/mojo-max-features.md) | 使えそうなMojoとMAXの機能の一覧と優先順位 |
| [mojo-only.md](docs/mojo-only.md) | **普段の実行をPythonからMojoへ移した記録** |
| [max-model.md](docs/max-model.md) | MAXのモデルの定義に自作の部品を入れる試験と、エンジンを移した記録 |
| [max.md](docs/max.md) | 測定の注意と、MAXについて分かったこと |

`.max-cache/`（コンパイル結果）もGitに含めません。

## 使い方

必要なもの: Docker、NVIDIA GPU、`modular/max-nvidia-full:26.8.0` イメージ、空きディスク約25GB（Qwen3.6はモデルだけで21GB）。検証と測定の一部には [uv](https://docs.astral.sh/uv/) も要ります。

gpt-oss-20bは [ggml-org/gpt-oss-20b-GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) の `gpt-oss-20b-MXFP4.gguf`、Gemma 4は `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`、Qwen3.6は [ggml-org/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) の `Qwen3.6-35B-A3B-Q4_K_M.gguf`（RAM 32GBが必要）を使います。

**ターミナルで会話する**（`/new` で新しい会話、`/bye` で終わる、答えの途中の Ctrl+C で止める、`/think off` で考えずにすぐ答える、`/think on` で考えてから答える）:

```bash
./llm chat フォルダ/gpt-oss-20b-MXFP4.gguf
```

最初の1回は、エンジンのコンパイルとモデルの準備を自動で行います。`engine/models/` や `engine/gpu/` を変えたときは、`./llm prepare フォルダ/モデル.gguf` で準備し直します。

**OpenAI互換の窓口**（OpenAIのAPI向けに作られたプログラムから使う。番号は環境変数 `PORT` で変えられる）:

```bash
./llm serve フォルダ/gpt-oss-20b-MXFP4.gguf
```

- 接続先は `http://127.0.0.1:8090/v1`。このPCの中からだけ使えます。環境変数 `ENGINE_API_KEY` を付けて起動すると、その鍵が必要になります。
- 使えるのは `/v1/models` と `/v1/chat/completions`（まとめて返す、少しずつ返す）。
- **道具の呼び出し**（`tools`、`tool_choice`）と、**決まった形の答え**（`response_format` の `json_object` と `json_schema`）が使えます。JSONの形のうち、`pattern` や `minimum` などは未対応で、使うと理由を付けて断ります。
- `max_tokens`、`stop`、`temperature`、`top_k`、`top_p`、`min_p`、`seed`、`reasoning_effort` に対応しています。指定しないと、モデルのファイルにある推奨値で選びます。`temperature` を0にすると、いつも最有力の言葉を選びます。
- 考えは、答えと分けて `reasoning_content` に入れます。Gemma 4は、`reasoning_effort` を付けたときだけ考えます。Qwen3.6はいつも考え、`none` を付けたときだけ考えません。

どちらも、次の設定ができます。

| 設定 | 意味 | 標準 |
|---|---|---|
| `--length` | 1つの会話の長さの上限（トークン） | 32768 |
| `--vram` | 使うVRAMの上限（MiB） | 空いている分から300を引いた量 |
| `--think`（チャットだけ） | `off` は考えずに答える、`on` は考えてから答える。gpt-ossは考えるのをやめられないので、`off` でも少し考える | モデルの普段どおり |
| `--keep` | 離れている会話を覚えておくRAM（MiB） | 空いているRAMから自動（最大2048） |

**渡した文章に答え、速さを表示する**（文章をいくつか並べると、1つの会話になる）:

```bash
./llm say フォルダ/gpt-oss-20b-MXFP4.gguf "日本の四季を紹介してください。"
```

**Mojoに移す前のPythonの版**も、検査の見本として残してあります。`MODELS=フォルダ ./run.sh engine/chat.py /models/モデル.gguf`、`SERVE=8090 MODELS=フォルダ ./run.sh engine/server.py /models/モデル.gguf` で動きます。

最初に作ったモデル、OLMoEの準備は [docs/olmoe.md](docs/olmoe.md) にあります。

検証と測定:

| コマンド | 確かめること | 目安 |
|---|---|---|
| `tests/cpu/run.sh フォルダ/モデル.gguf`（先に `./llm prepare` で準備する） | **Mojoのエンジンが、Pythonの版と同じ答えを出すか。** 言葉の選び方、JSONの形、文字の変換、計算の結果の数字、会話の使い回し | 3〜5分 |
| `python3 tests/cpu/growth.py 8090 鍵 コンテナの名前 5`（窓口を起動しておく） | 使い続けてもメモリが増えないか | 2分 |
| `tests/cpu/without_python.sh フォルダ/モデル.gguf` | PythonもMAXの道具も入っていないUbuntuで動くか | 30秒 |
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
| `MODELS=フォルダ ./run.sh tests/qwen36_parts.py /models/Qwen3.6のGGUF` | Qwen3.6だけの計算（線形の注意機構とエキスパート）が正しいか | 1分 |
| `MODELS=フォルダ ./run.sh tests/reuse.py /models/GGUF data/gpt_oss/reference_long.json 23`（Gemma 4は `data/gemma4/…` と72、Qwen3.6は `data/qwen36/…` と70） | 会話の新しい部分だけを読んでも答えが同じか、縮んだ時間 | 1〜2分 |
| `.venv/bin/python tests/make_gguf_reference.py GGUF data/gpt_oss/reference_longest.json 96 longest` | （準備）同じく、7,690〜25,705トークンの3つの文章。置き場の数は、gpt-ossが22、Gemma 4が70 | 2分 |
| `MODELS=フォルダ ./run.sh tests/answers.py /models/GGUF` | 考え、答え、道具の呼び出しを正しく分けるか | 数秒 |
| `uvx --with numpy --with jsonschema python tests/forms.py` | 決まった形の答えの判定が、別のプログラムと同じか | 数秒 |
| `uvx --with numpy python tests/sampling.py` | 言葉を正しい割合で選ぶか | 1分 |
| `uvx --with openai python tests/server.py 8090 鍵`（窓口を起動しておく） | OpenAIのライブラリから窓口を正しく使えるか | 1分 |
| `MODELS=フォルダ ./run.sh benchmarks/reading.py /models/gpt-ossのGGUF data/gpt_oss/reference_long.json parts`（`copies`、`whole` も） | gpt-ossで長い入力を読む時間の内訳 | 各1〜2分 |
| `python3 benchmarks/servers.py http://127.0.0.1:8090/v1 鍵 2`（窓口を起動しておく） | **どのエンジンも同じ方法で測る。** 最初の言葉までと、書く速さ | 2分 |
| `python3 benchmarks/servers_llama.py GGUF 8080 2` | 同じことを llama.cpp で（8080は置き場のMiB） | 2分 |
| `./run.sh benchmarks/products.py`、`benchmarks/attention.py` | 掛け算だけ、注意機構だけの速さ | 各30秒 |
| `MODELS=フォルダ ./run.sh benchmarks/working_memory.py /models/GGUF 4 7000` | 一度に読むトークン1つあたりのVRAM | 30秒 |
| `MODELS=フォルダ ./run.sh benchmarks/gemma4_breakdown.py /models/Gemma4のGGUF` | Gemma 4の時間の内訳 | 4分（ほとんどコンパイル） |
| `MODELS=フォルダ ./run.sh benchmarks/replay.py /models/Gemma4のGGUF data/gemma4/reference.json` | 仕事を記録して再生する効果と、答えが同じか | 4分 |
| `.venv/bin/python benchmarks/against_llama.py Gemma4のGGUF 3` | Gemma 4の速さを llama.cpp と比べる（長い入力は、後ろに `64 data/gemma4/reference_long.json`） | 15〜30分 |
| `.venv/bin/python benchmarks/llama_cpp.py GGUFファイル` | llama.cpp との速度の比較（16bit） | 約30分 |
| `.venv/bin/python benchmarks/llama_cpp.py Q8のGGUF エキスパートだけQ8のGGUF --only ours-8,llama-gpu,ours-8e,llama-gpu@1 --rounds 3` | 同じく8bit | 約15分 |

`make_gguf_reference.py`、`gguf_model.py`、`replay.py`、`against_llama.py` は、gpt-ossのGGUFと `data/gpt_oss/` を渡せば、gpt-ossでも同じように使えます（長い文章の置き場は23個）。Qwen3.6は `data/qwen36/` と置き場80個です。

比較には、公式の [allenai/OLMoE-1B-7B-0924-Instruct-GGUF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF) のf16版（約14GB）と、
`ghcr.io/mostlygeek/llama-swap:cuda` イメージが必要です（版はスクリプトに固定してあります。Docker以外で動かすときは、環境変数 `LLAMA_CONTAINER` にコマンドを書きます）。

エンジンと比較はVRAMを約7.5〜11GB使うので、他のGPUの検証と同時に動かさないでください。

## ライセンスと参考にしたもの
このリポジトリのコードは [Apache License 2.0 with LLVM Exceptions](LICENSE) です。

- `engine/gpu/lookup.mojo` は、modular/modular の `max/kernels/src/kv_cache/hisparse.mojo`（Copyright (c) 2026, Modular Inc.、同じライセンス）の設計を参考に書いたものです。計算の部分（`engine/gpu/product.mojo`）は、同じく `linalg/grouped_gemv.mojo` を参考にしています。
- `engine/gpu/tiles.mojo` と `attention_tiles.mojo` は、modular/modular の公開部品 `max/gpu/compute`（同じライセンス）を使っています。
- `engine/tokenizer.py` のGPT-4oの単語の分け方（正規表現）と、それをMojoで書き直した `engine/cpu/letters.mojo` は、OpenAIの [tiktoken](https://github.com/openai/tiktoken)（MIT License、Copyright (c) 2022 OpenAI, Shantanu Jain）のものです。
- 同じ2つのファイルのQwenの単語の分け方は、[Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) の `tokenizer.json`（Apache License 2.0）のものです。
- `engine/gpu/delta.mojo` の計算式は、Hugging Face [Transformers](https://github.com/huggingface/transformers)（Apache License 2.0）の `torch_recurrent_gated_delta_rule` と同じものです。
- MAX本体とモデルは含みません。それぞれのライセンスに従って、各自で入手してください。
- 個人の実験であり、Modularの製品ではなく、Modularの承認や検証を受けたものでもありません。
