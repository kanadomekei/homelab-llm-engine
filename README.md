# homelab-llm-engine

Running a mixture-of-experts model larger than VRAM on one home GPU: every expert stays in pinned RAM, and an LRU cache
keeps the recently used ones in VRAM. The models are put together from Modular MAX's parts and our own, the engine and the GPU's work are written in Mojo, and an
OpenAI-compatible server makes it usable. Python only prepares a model, once. With Qwen3.6, gpt-oss-20b and Gemma 4 it is faster than llama.cpp at the same VRAM. A learning project; the docs are in Japanese.

VRAMより大きなMoEモデルを、自宅のGPU 1枚で動かすエンジンです。
エキスパート（MoEの計算部品）は全部RAMに置き、最近使ったものだけをGPUに残します。足りないものはGPUがRAMから直接読みます。
モデルは [Modular MAX](https://docs.modular.com/max) の部品と自作の部品で組み立て、エンジンとGPUの処理はMojoで書いています。Pythonは、モデルを最初に1回準備するときだけ使います。MAX本体は改造していません。学習・研究用です。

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
- 普段の実行はMojoとMAXだけで、Pythonは要らない。起動は約7〜18秒。上の表はPythonで書いた前の版の数字だが、読む速さと書く速さは同じ（[記録](docs/log/mojo-only.md)）。
- MojoとMAXの特徴をどう活かしているかは [docs/design.md](docs/design.md)。

### 今の制限
**対応モデル以外には、llama.cpp を勧めます。**
- 普段使えるのは、Qwen3.6-35B-A3B、Qwen4-35B-A3B、gpt-oss-20b、Gemma 4 26B-A4B、Inkling 2 Miniの5つ。6つ目のLFM2.5-24B-A2Bは、試験用に作ったファイルで動いた段階（[記録](docs/log/lfm25.md)）。扱えるのは文章だけで、画像は扱えない。
- NVIDIAのGPUだけ（ただし GPU 固有命令は `kernels/products/arch.mojo` の 2 箇所に隔離済み）。試したのはRTX 4070だけ。
- Qwen4は、llama.cppとの答えのずれがほかのモデルより大きい（最有力の言葉の一致が96%、ほかは97.4〜99%）。エンジンの誤りではなく、Qwen4がごく小さな丸めの差に敏感なため。llama.cppも、読み方を変えると自分自身と同じだけずれる（[記録](docs/log/qwen4.md)）。
- 質問には1つずつ順番に答える。
- 起動は、gpt-ossが約7秒、Gemma 4が約8.5秒、Qwen3.6・Qwen4が約17〜18秒（llama.cpp は3〜18秒）。モデルを初めて使うときは、準備に数分かかり、ディスクを1.3〜2.1GB使う。
- エキスパートを全部RAMに固定するので、RAMを13〜17GB、Qwen3.6・Qwen4では約20GB使う（Qwen4の11.5GBのn-gram表はSSDに置いたまま並列で読む）。

## 使い方

必要なもの: NVIDIAのGPUがあるLinux、[pixi](https://pixi.sh) 0.87以上、空きディスク約20GB（Qwen3.6はモデルだけで21GB、Qwen4は33GB）。MojoやMAXは、最初の命令のときにpixiが決まった版を入れます。

使えるモデル:
- gpt-oss-20b: [ggml-org/gpt-oss-20b-GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) の `gpt-oss-20b-MXFP4.gguf`
- Gemma 4: `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`
- Qwen3.6（RAM 32GBが必要）: [ggml-org/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) の `Qwen3.6-35B-A3B-Q4_K_M.gguf`
- Inkling 2 Mini: [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) の `Inkling-2-Mini-UD-Q4_K_M.gguf`（16.6GB）。書く速さは llama.cpp と同じくらい、読む速さは約1.7倍（[記録](docs/log/inkling.md)）
- Qwen4（RAM 32GB・NVMe SSD推奨）: `Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf`（3分割GGUF）

**最初に1回だけ、モデルを置いているフォルダを教える**（いくつでも並べられます。あとは `pixi run models` で一覧が見られます）:

```bash
pixi run models フォルダ [フォルダ...]
```

**ターミナルで会話する**（モデルは名前の一部で選びます。`/new` で新しい会話、`/bye` で終わる、答えの途中の Ctrl+C で止める、`/think off` で考えずにすぐ答える、`/think on` で考えてから答える）:

```bash
pixi run chat gpt-oss
```

窓口（下の `pixi run serve`）が動いていれば、会話もその窓口のエンジンを使います。エンジンを2つ起動するとVRAMが足りないためです。動いていなければ、自分でエンジンを起動し、終わるときに止めます。

最初の1回は、エンジンのコンパイルとモデルの準備を自動で行います。MojoやMAXの版を変えたときも、自動で準備し直します。`models/` や `kernels/` を変えると、準備のし直しを勧める1行が出ます（`pixi run prepare gpt-oss`）。会話の記憶（KVキャッシュ）を8bit（FP8。半分のVRAM、長い文脈向け）にしたいときは、`pixi run prepare gemma-4-26B --fp8-kv on` とします。この設定は次に準備し直しても残り、`--fp8-kv off` で戻ります。

**OpenAI互換の窓口**（OpenAIのAPI向けに作られたプログラムから使う）:

```bash
pixi run serve
```

- 接続先は `http://127.0.0.1:8090/v1`。このPCの中からだけ使えます。環境変数 `ENGINE_API_KEY` を付けて起動すると、その鍵が必要になります。ブラウザで開いた、よそのWebページからの依頼は断ります。
- **質問が来るまで、GPUもRAMも使いません。** 質問が来たら、書かれているモデル（`model`。名前の一部でもよい）でエンジンを起動します。別のモデルへの質問が来たら、書いている途中の答えを待ってから切り替えます。10分間質問がなければ、エンジンを止めてメモリを返します。
- 使えるのは `/v1/models`（準備したモデルの一覧）と `/v1/chat/completions`（まとめて返す、少しずつ返す）。`/unload` にPOSTすると、すぐにエンジンを止めます。`/health` で、動いているモデルが分かります。
- `pixi run serve gpt-oss` のようにモデルを書くと、すぐに起動し、そのモデルだけを動かし続けます。依頼に書かれたモデル名は見ません。
- **道具の呼び出し**（`tools`、`tool_choice`）と、**決まった形の答え**（`response_format` の `json_object` と `json_schema`）が使えます。JSONの形のうち、`pattern` や `minimum` などは未対応で、使うと理由を付けて断ります。空の `enum` のように、どんな答えも合わない形も断ります。
- `max_tokens`、`stop`、`temperature`、`top_k`、`top_p`、`min_p`、`seed`、`reasoning_effort` に対応しています。指定しないと、モデルのファイルにある推奨値で選びます。`temperature` を0にすると、いつも最有力の言葉を選びます。
- 考えは、答えと分けて `reasoning_content` に入れます。Gemma 4は、`reasoning_effort` を付けたときだけ考えます。Qwen3.6はいつも考え、`none` を付けたときだけ考えません。
- **考える長さの上限**は、窓口全体なら `--think-limit`、依頼ごとなら `thinking_token_budget`（または `thinking_budget_tokens`）で決めます。依頼の値が優先です。上限に来ると、エンジンが考えを終わらせ、そこまでの考えをもとにモデルが答えを書きます。`max_tokens` があるときは、答えの分を残すため、上限をその4分の3までにします。

どちらも、次の設定ができます。`--length` `--vram` `--keep` `--disk` `--spec` はエンジンを起動するときの設定なので、チャットに付けると、窓口を使わずに自分でエンジンを起動します。

| 設定 | 意味 | 標準 |
|---|---|---|
| `--length` | 1つの会話の長さの上限（トークン） | 32768 |
| `--port` | 窓口が待ち受ける番号。チャットでは、使う窓口の番号 | 8090 |
| `--idle`（モデルを書かない窓口だけ） | 質問がないまま何分たったら、エンジンを止めるか | 10 |
| `--vram` | 使うVRAMの上限（MiB） | 空いている分から300を引いた量 |
| `--temperature`（チャットだけ） | 言葉の選び方の幅。0なら、いつも最有力の言葉 | モデルの推奨値 |
| `--think`（チャットだけ） | `off` は考えずに答える、`on` は考えてから答える。gpt-ossは考えるのをやめられないので、`off` でも少し考える | モデルの普段どおり |
| `--think-limit` | 考える長さの上限（トークン）。考えすぎて答えが出ないときに付ける。難しいコードなら `8000` くらい。短いほど早く答えるが、間違いが増える | 上限なし |
| `--keep` | 離れている会話を覚えておくRAM（MiB） | 空いているRAMから自動（最大2048） |
| `--disk` | 最近の会話（モデルごとに4つまで）を、静かになったときとエンジンが止まるときにSSDへ保存し、次に起動したときに使うか（`on` / `off`、または保存先のフォルダー） | 窓口は `on`、チャットは `off` |
| `--spec` | 前に出た言葉の並びから続きを予想し、まとめて確かめるか（`on` / `off`）。得にならない文章では、自分で休む | `on` |

**1回だけ答え、速さを表示する**（文章をいくつか並べると、1つの会話になる）:

```bash
pixi run say gpt-oss "日本の四季を紹介してください。"
```

窓口で話した会話は `data/conversations/` に残ります（自分だけが読めるファイル。会話の文章がトークンの番号で入っています）。残したくなければ `--disk off` を付け、消したければこのフォルダーを消してください。

エンジンは、使うRAMとCPUに上限を付けて動かします（systemd）。窓口のほかは、インターネットにつなげません。

## 構成

```
cli/          命令、チャット、HTTPの窓口、モデル管理、systemdの制限（Rust）
engine/       計算の実行、会話の記憶、文字とトークン（Mojo）
kernels/      GPUの計算（Mojo）
models/       モデルの定義と準備（Python）。1系統1ファイルが families/、共通の部品は shared/
format/       Rust・Mojo・Pythonの間の約束。番号や名前、伝言の見本。3つの言語の検査が、同じものを読む
tests/        検査。engine/ はエンジン（Mojo）、server/ は窓口とチャット（Python）、cases/ は見本
tools/        必要なときに動かす道具。new_model/ は新しいモデルを足すとき（1層ずつ比べる、見本を作る、VRAMを測る）、
              measure/ は速さと賢さの測定（exams/ は試験の問題と採点のしかた）、texts/ は測定に使う文章
docs/         今の説明。これまでの記録は log/
data/         準備したモデルなど。Gitに入れない
pixi.toml     道具の版と、命令の一覧
```

| `cli/src/` | 内容 |
|---|---|
| `main.rs` | 命令の振り分け |
| `http/front.rs` | **HTTPの窓口はここだけ。** 鍵とモデル名を確かめ、質問をエンジンに渡し、答えを返す |
| `http/openai.rs` | **OpenAIのAPIの形はここだけ。** 依頼をエンジンへの質問に直し、エンジンの言葉を答えに直す |
| `engine/running.rs`、`mod.rs` | **エンジンの起動と停止。** 答えを書いている間は止めない、落ちたら起動し直す |
| `engine/process.rs`、`lines.rs` | エンジンのプログラム1つ、標準入出力の1行ずつの伝言 |
| `chat/mod.rs`、`terminal.rs`、`client.rs` | ターミナルの会話と `say`、行の入力、動いている窓口のエンジンか自分で起動したエンジンに同じやり方で聞く |
| `prepare/mod.rs`、`models.rs`、`prepared.rs` | エンジンのコンパイルとモデルの準備、GGUFのモデルを探す・一覧にする、準備が今のコードとMojo・MAXの版に合っているかの判定 |
| `template.rs` | 会話を、モデルが学習した形の1つの文章に組み立てる（[minijinja](https://github.com/mitsuhiko/minijinja)） |
| `limited.rs` | `systemd-run` によるRAM・CPU・ネットワークの制限と、メモリの見張り |
| `bin/llm-checks.rs` | `pixi run test`。使う人のプログラム（`llm-cli`）には入らない |

| `engine/` | 内容 |
|---|---|
| `main.mojo` | 入り口。モデルを1つ読み、質問を待つ |
| `runtime/engine.mojo`、`budget.mojo` | **エンジンの本体**。設定（`Settings`）、1回分の計算、VRAMの配分 |
| `runtime/runner.mojo` | GPUで計算を走らせる。MAX、設計図、入出力の場所、サイズ別（1・2・4・8トークン）の記録と再生 |
| `runtime/reading.mojo` | 会話の新しい部分を、少しずつ読む |
| `runtime/experts.mojo`、`words.mojo` | エキスパートの置き場（RAMとVRAM）、言葉の表とQwen4のn-gram表 |
| `runtime/max_c.mojo`、`model.mojo`、`weights.mojo` | MAXをC言語用の入口から呼ぶ、準備したモデルを読む、重みを並べ替える |
| `memory/places.mojo` | **どこから続けられるかを決める。** 数字だけの計算なので、GPUなしで検査できる |
| `memory/conversations.mojo` | **会話の記憶**。決まったとおりに、VRAM・RAM・SSDの間でデータを動かす |
| `memory/layers.mojo`、`disk.mojo` | 層の種類ごとの出し入れ、SSDのファイル |
| `text/tokenizer.mojo`、`letters.mojo` | 文字とトークンの変換、単語分割・Unicode正規化 |
| `text/limit.mojo` | 長すぎる考えを終わらせ、答えを書かせる |
| `text/readers.mojo`、`pieces.mojo`、`families/` | 考え・答え・道具の呼び出しへの分離。書き方はモデルの系統ごとに `families/` の1ファイル |
| `text/grammar.mojo`、`schema.mojo`、`forms.mojo` | 決まった形（JSON）の文法、JSON Schemaを文法に直す、合う言葉だけに絞る |
| `text/picking.mojo` | 次の言葉を選ぶ |
| `front/arguments.mojo` | 起動のときの設定を読む |
| `front/service.mojo`、`question.mojo` | CLIとの1行ずつのやりとり、会話をSSDに書く時機、質問を計算の仕事に直す |
| `front/answering.mojo`、`drafts.mojo` | 1つの答えを書き進める、続きの予想 |
| `base/json.mojo`、`system.mojo` | JSON、ファイルとメモリ |

| `kernels/` | 内容 |
|---|---|
| `pointers.mojo` | GPUカーネル呼び出し用のポインタ変換と MAX `Workspace`（一時領域）の共通ヘルパー |
| `experts/state.mojo`、`lookup.mojo` | **置き場の本体**。エキスパートを探し、RAMから運ぶ |
| `experts/order.mojo`、`moe.mojo`、`join.mojo` | 仕事をエキスパートごとに並べる、エキスパートを運びながら計算する、その答えを足し合わせる |
| `products/weights.mojo`、`arch.mojo` | **重みの形式**（Q4_0、MXFP4、NVFP4、Q4_K、8bit）と、GPU固有命令の隔離先（`dp4a_s8`、`mma_s8`、`byte_permute`） |
| `products/many_tokens.mojo` | 行列専用の回路（Tensor Core）と `TileTensor` で、たくさんのトークンをまとめて掛け算する |
| `products/one_token.mojo` | 1トークンの掛け算 |
| `products/linear.mojo`、`dense.mojo`、`numbers.mojo` | エキスパート以外の行列、普通のMLP、活性化と丸め |
| `attention/step.mojo`、`tiles.mojo`、`turn.mojo`、`chosen.mojo` | 注意機構の入り口・計算・準備（BF16 / FP8 KVキャッシュ対応）、Qwen4の選択的注意機構 |
| `attention/hold.mojo` | Inklingの注意機構の準備。位置で回す代わりに、長さをそろえ、「どの距離を重く見るか」を出す |
| `mixing/states.mojo`、`tokens.mojo` | Inklingの2つの混ぜ合わせ。前のブロックや前の周の結果から、直前の3トークンから |
| `attention/delta.mojo`、`products/mixer.mojo` | 線形の注意機構（Qwen3.6・Qwen4）、Qwen4の4本枝残差の融合カーネル（`mixer.up_mix`） |

| `models/` | 内容 |
|---|---|
| `families/gemma4.py`、`gpt_oss.py`、`qwen36.py`、`qwen4.py`、`lfm25.py`、`inkling.py` | そのモデルだけのもの。大きさ、層の組み立て、重みの名前 |
| `families/qwen.py` | Qwen3.6とQwen4に共通のもの |
| `__main__.py` | 設計図と重みを、エンジンが読む形で保存する |
| `shared/model.py`、`modules.py`、`layers.py` | どのモデルにも共通の骨組み（大きさ、層を順に通る道、重みを入れてグラフにする）、層の部品、GPUの計算の呼び出し |
| `shared/memories.py` | 層が会話の何を覚えるか（全部・最近の分・決まった大きさ）。エンジンも同じ3つの名前を使う |
| `shared/gguf.py`、`tokens.py`、`sources.py` | GGUFを読んで重みを取り出す、文字の変換に要るものと会話の形を取り出す、準備に使ったコードを覚える |
| `shared/agreed.py` | `format/` の約束を読む |

| 文書 | 内容 |
|---|---|
| [comparison.md](docs/comparison.md) | **llama.cpp、Strataとの比較** |
| [design.md](docs/design.md) | **設計。MojoとMAXをどう活かしているか** |
| [next.md](docs/next.md) | 次にすることと、Rustとの分担 |
| [log/](docs/log/README.md) | これまでに調べたこと、試したこと、測ったこと |

## 開発

命令の一覧は `pixi task list` で見られます。

| 命令 | すること | 目安 |
|---|---|---|
| `pixi run check` | **GPUを使わない検査を全部。** 変更したら、まずこれ | 1分 |
| `pixi run test gpt-oss` | **エンジンの検査を全部。** 後ろに `kernels format picking forms places template text answers reuse saved drafts walk room numbers` のどれかを付けると、それだけ | 5〜8分 |
| `pixi run -e light check-light` | そのうち、MojoもGPUも要らないもの。GitHubも、変更のたびにこれを動かす（`.github/workflows/check.yml`） | 1分 |
| `pixi run test-operations` | GPUの計算を1つずつ、NumPyの素直な計算と比べる（注意機構、混ぜ合わせ、選択、線形の注意機構、エキスパートの置き場、MLP）。モデルは要らない。`kernels/` を変えたらこれ | 1分 |
| `pixi run test-quick` | そのうちGPUを使わないものを、準備したモデル全部で。置き場所が分からず検査しなかったモデルは、名前を出す | 30秒 |
| `pixi run test-server` | 動いている窓口を、OpenAIのライブラリから検査する | 1分 |
| `pixi run test-serving` | モデルの切り替え、時間がたったら止まること、落ちたときの立て直し。偽のエンジンを使う。モデルの名前を2つ付けると、本物で確かめる（5分） | 30秒 |
| `pixi run test-chat` | ターミナルの会話。偽のエンジンを使い、キーを打って画面を見る | 30秒 |
| `pixi run test-cli-code` | Rustのコードの検査 | 10秒 |
| `pixi run test-hours 2` | 何時間も使い続ける。行儀の悪い使い方（途中で切る、長すぎる、壊れた質問）も混ぜる | 指定した時間 |
| `pixi run layers MODEL` | 新しいモデルを、1層ずつ素直な計算と比べる（`tools/new_model/plain/`） | 1分 |
| `pixi run cases MODEL.gguf TOKENIZER.json 名前` | 新しいモデルの文字の変換と会話の形の見本を、公開元のトークナイザーから作る | 1分 |
| `pixi run test-memory 8090 none 5` | 動いている窓口のメモリが、使い続けても増えないか | 2分 |
| `pixi run test-alone gpt-oss` | PythonもMojoも入っていないUbuntuで動くか（Dockerが必要） | 30秒 |
| `pixi run reference gpt-oss` | 検査の見本にする llama.cpp の答えを記録する（Dockerが必要） | 数分 |
| `pixi run bench` | 動いている窓口の速さを測る。ほかのエンジンの窓口も測れる | 2分 |
| `pixi run bench-llama gpt-oss 8080 2` | 同じことを llama.cpp で（8080は置き場のMiB。Dockerが必要） | 2分 |
| `pixi run score gpt-oss` | **問題を解かせて点数を付ける。** 前に受けた試験があれば、違う結果になった問題も出す。`full` を付けると詳しい試験（Gemma 4で27分）、`--think` を付けると考えてから答える（[説明](docs/log/tools.md)） | 3〜7分 |
| `pixi run lint`、`pixi run format` | Pythonのコードの間違いを探す、直す | 数秒 |
| `pixi run sizes`、`pixi run clean` | ディスクの使い方を見る、作り直せるものを消す | 数秒 |

検査の中身:

| 名前 | 確かめること | 比べる相手 |
|---|---|---|
| `kernels` | 重みの形式ごとに、GPUの掛け算が正しいか。かかる時間も出す | CPUで素直に計算した答え |
| `format` | Mojoの番号や伝言の形が、RustとPythonと同じか | `format/` |
| `picking` | 言葉を正しい割合で選ぶか | 計算した確率 |
| `forms` | JSONの形に合う文章の判定 | `tests/cases/` に記録した例 |
| `template` | 会話を1つの文章に組み立てる | `tests/cases/` に記録した、Jinja2の結果 |
| `places` | 会話のどこから続けるかの判断。でたらめな順の質問を、層の種類ごとに3,000問 | 遅くて素朴な数え方 |
| `text` | 文字の変換、答えの仕分け | `tests/cases/` に記録した例 |
| `answers` | 答えが正しいか、GPUに置いたエキスパートがRAMのものと同じか | llama.cpp の答え（先に `pixi run reference` で記録する）。揺れやすいモデルでは、llama.cpp自身の揺れとも比べる |
| `reuse` | 会話の新しい部分だけを読んでも、答えが同じか | 全部読み直した答え |
| `saved` | SSDから戻した会話でも答えが同じか。壊れたファイルがあっても動くか | 全部読み直した答え |
| `drafts` | 続きの予想が外れても、跡が残らないか。どれだけ速くなるかも出す | 予想なしの答え |
| `walk` | 会話をでたらめな順に続ける、戻る、枝分かれさせる、再起動する。それでも答えが同じか | 全部読み直した答え |
| `room` | VRAMを使えるだけ使った状態で、いろいろな長さを読んだ後も、いちばん長い単位を読めるか | |
| `numbers` | 変更の前後で、計算の結果の数字が全部同じか | 最初に動かしたときの記録 |
| `working` | 検査ではない。一度に読む1トークンあたりのVRAMを測り、`models/` に書く値を決める。名前を書いたときだけ動く | |

llama.cpp を動かすには、`ghcr.io/mostlygeek/llama-swap:cuda` イメージが必要です（版は固定してあります。Docker以外で動かすときは、環境変数 `LLAMA_CONTAINER` にコマンドを書きます）。エンジンはVRAMを約7.5〜11GB使うので、GPUを使うものを同時に動かさないでください。

## ライセンスと参考にしたもの
このリポジトリのコードは [Apache License 2.0 with LLVM Exceptions](LICENSE) です。

- `kernels/experts/lookup.mojo` は、modular/modular の `max/kernels/src/kv_cache/hisparse.mojo`（Copyright (c) 2026, Modular Inc.、同じライセンス）の設計を参考に書いたものです。計算の部分（`kernels/products/one_token.mojo`）は、同じく `linalg/grouped_gemv.mojo` を参考にしています。
- `kernels/products/many_tokens.mojo` と `kernels/attention/tiles.mojo` は、modular/modular の公開部品 `max/gpu/compute`（同じライセンス）を使っています。
- `engine/text/letters.mojo` のGPT-4oの単語の分け方は、OpenAIの [tiktoken](https://github.com/openai/tiktoken)（MIT License、Copyright (c) 2022 OpenAI, Shantanu Jain）のものです。
- 同じファイルのQwenの単語の分け方は、[Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) の `tokenizer.json`（Apache License 2.0）のものです。
- `kernels/attention/delta.mojo` の計算式は、Hugging Face [Transformers](https://github.com/huggingface/transformers)（Apache License 2.0）の `torch_recurrent_gated_delta_rule` と同じものです。
- `cli/` は、Rustの公開部品を使っています（`cli/Cargo.toml`）。会話の組み立ては、Armin Ronacherさんの [minijinja](https://github.com/mitsuhiko/minijinja)（Apache License 2.0）です。
- `pixi run score` は、EleutherAIの [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)（MIT License）を使います。問題集とともに、最初に使ったときに取得します。
- MAX本体とモデルは含みません。それぞれのライセンスに従って、各自で入手してください。
- 個人の実験であり、Modularの製品ではなく、Modularの承認や検証を受けたものでもありません。
