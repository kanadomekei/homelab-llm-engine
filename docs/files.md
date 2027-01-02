# ファイルの一覧

どこに何があるか。仕組みの説明は [design.md](design.md)。

| `cli/src/` | 内容 |
|---|---|
| `main.rs` | 命令の振り分け |
| `http/front.rs` | **HTTPの窓口はここだけ。** 鍵とモデル名を確かめ、質問をエンジンに渡し、答えを返す |
| `http/openai.rs` | **OpenAIのAPIの形はここだけ。** 依頼をエンジンへの質問に直し、エンジンの言葉を答えに直す |
| `http/messages.rs`、`responses.rs`、`parts.rs` | AnthropicのAPIと、OpenAIの新しいAPI。どちらも `openai.rs` の形に直して渡し、答えを自分の形に直す。`parts.rs` は両方が使う小さな部品 |
| `engine/running.rs`、`mod.rs` | **エンジンの起動と停止。** 答えを書いている間は止めない、落ちたら起動し直す |
| `engine/process.rs`、`lines.rs` | エンジンのプログラム1つ、標準入出力の1行ずつの伝言 |
| `engine/stats.rs` | 起動してからの速さなどを足し合わせる（`/stats`） |
| `chat/mod.rs`、`terminal.rs`、`client.rs` | ターミナルの会話と `say`、行の入力、動いている窓口のエンジンか自分で起動したエンジンに同じやり方で聞く |
| `prepare/mod.rs`、`models.rs`、`prepared.rs` | エンジンのコンパイルとモデルの準備、GGUFのモデルを探す・一覧にする、準備が今のコード・GPU・Mojo・MAXに合っているかの判定 |
| `prepare/gguf.rs`、`gpu.rs` | GGUFの先頭だけを読み、準備できないファイルを理由付きで断り、別のファイルに替わったことに気付く、GPUの種類を調べる |
| `template.rs` | 会話を、モデルが学習した形の1つの文章に組み立てる（[minijinja](https://github.com/mitsuhiko/minijinja)） |
| `limited.rs` | `systemd-run` によるRAM・CPU・ネットワークの制限と、メモリの見張り。止められたときは、その理由（RAM不足など）を言う |
| `bin/skiff-checks.rs` | `pixi run test`。使う人のプログラム（`skiff`）には入らない |

| `engine/` | 内容 |
|---|---|
| `main.mojo` | 入り口。モデルを1つ読み、質問を待つ |
| `plan/` | **決めるだけの計算。** 数字を受け取り、数字を返す。MAXもGPUもファイルも知らないので、GPUなしで何千通りも検査できる |
| `plan/places.mojo` | どこから続けられるか |
| `plan/shapes.mojo`、`budget.mojo` | 会話と戻り点が何バイトか、VRAMの配分と、会話に使うRAMの上限 |
| `runtime/engine.mojo` | **エンジンの本体**。設定（`Settings`）、1回分の計算 |
| `runtime/measuring.mojo` | 準備の最後に1回だけ、計算に要るVRAMを測る |
| `device/` | **GPUに聞くことはここだけ。** 種類、空いているVRAM。ほかのファイルは `__init__.mojo` から受け取り、メーカーごとの中身は `nvidia.mojo` |
| `runtime/runner.mojo` | GPUで計算を走らせる。MAX、設計図、入出力の場所、サイズ別（1・2・4・8トークン）の記録と再生 |
| `runtime/reading.mojo` | 会話の新しい部分を、少しずつ読む |
| `runtime/experts.mojo`、`usage.mojo` | エキスパートの置き場（RAMとVRAM）、よく使うものをSSDに覚えておき、起動のときに先に置く |
| `runtime/words.mojo`、`pairs.mojo` | 言葉の表、Qwen4だけが使うn-gram表（SSDから読む） |
| `runtime/max_c.mojo`、`prepared.mojo`、`weights.mojo` | MAXをC言語用の入口から呼ぶ、準備したモデルを読む、重みをまとめて並べ替える（1つずつの形は `shared/forms/`） |
| `memory/conversations.mojo` | **会話の記憶の入り口**。新しい質問が来たら、いちばん得な所から続けられるようにする |
| `memory/vram.mojo`、`ram.mojo`、`stored.mojo` | 今の会話（VRAM）、ほかの会話と、どれを忘れるか、SSDへの書き出しと読み戻し |
| `memory/layers.mojo`、`disk.mojo` | 層の種類ごとの出し入れ、SSDのファイルの形と、どれを置き換えるか |
| `text/tokenizer.mojo`、`letters.mojo` | 文字とトークンの変換、単語分割・Unicode正規化 |
| `text/limit.mojo` | 長すぎる考えを終わらせ、答えを書かせる |
| `text/readers.mojo`、`pieces.mojo`、`families/` | 考え・答え・道具の呼び出しへの分離。書き方はモデルの系統ごとに `families/` の1ファイル |
| `text/grammar.mojo`、`schema.mojo`、`forms.mojo` | 決まった形（JSON）の文法、JSON Schemaを文法に直す、合う言葉だけに絞る |
| `text/kinds.mojo` | JSON Schemaが、どの種類の値（文字、数、一覧など）を許すか。引用符なしで書かれるQwenの引数を、正しい種類に直すのにも使う |
| `text/ranges.mojo`、`pattern.mojo` | 数の範囲と文字の範囲、正規表現（`pattern`）を文法に直す |
| `text/picking.mojo` | 次の言葉を選ぶ |
| `front/arguments.mojo`、`agreed.mojo` | 起動のときの設定を読む、設定の名前（`format/engine.json` から `pixi run agree` で作る） |
| `front/service.mojo`、`question.mojo` | CLIとの1行ずつのやりとり、2つの答えの交代、会話をSSDに書く時機、質問を計算の仕事に直す |
| `front/answering.mojo`、`drafts.mojo` | 1つの答えを書き進める、続きの予想 |
| `base/json.mojo`、`system.mojo` | JSON、ファイルとメモリ |

| `shared/` | エンジンとGPUの処理の両方が使うもの（Mojo） |
|---|---|
| `agreed.mojo` | `format/shared.json` から `pixi run agree` で作る。**手で直さない** |
| `cache_state.mojo` | エキスパートの置き場の「今どこに何があるか」の並び |
| `forms/` | **重みの形式**（Q4_0、Q4_K、8bit、MXFP4、NVFP4）。1つの形式について、GGUFの中の並び、RAMでの詰め方、GPUでの読み方を同じファイルに書く |

| `kernels/` | 内容 |
|---|---|
| `pointers.mojo` | GPUカーネル呼び出し用のポインタ変換と MAX `Workspace`（一時領域）の共通ヘルパー |
| `device/`、`device/nvidia/` | **1つのメーカーのGPU専用の部分と、その入り口（`__init__.mojo`）。** 行列専用の回路（Tensor Core）を使う掛け算（`product_tile.mojo`）と注意機構（`attention_tile.mojo`）、固有の命令（`instructions.mojo`）。ほかのファイルはどのGPUでも同じ |
| `experts/lookup.mojo` | **置き場の本体**。エキスパートを探し、RAMから運ぶ |
| `experts/order.mojo`、`moe.mojo`、`moe_steps.mojo`、`join.mojo` | 仕事をエキスパートごとに並べる、エキスパートを運びながら計算する（全体の流れと、その1段ずつ）、その答えを足し合わせる |
| `products/matrix.mojo` | すべての掛け算が受け取るもの。詰めた行列（`Matrix`）と、どの行を計算するか（`Rows`） |
| `products/one_token.mojo` | 1トークンの掛け算 |
| `products/linear.mojo`、`dense.mojo`、`numbers.mojo` | エキスパート以外の行列、普通のMLP、活性化（`Activation`）と丸め |
| `attention/step.mojo`、`turn.mojo`、`chosen.mojo` | 注意機構の入り口・準備（BF16 / FP8 KVキャッシュ対応）、Qwen4の選択的注意機構 |
| `attention/scores.mojo` | 注意機構の種類ごとに違う所だけ（全部を見る、Qwen4の選んだ所だけ、Inklingの距離付きなど） |
| `attention/hold.mojo` | Inklingの注意機構の準備。位置で回す代わりに、長さをそろえ、「どの距離を重く見るか」を出す |
| `mixing/states.mojo`、`tokens.mojo` | Inklingの2つの混ぜ合わせ。前のブロックや前の周の結果から、直前の3トークンから |
| `attention/delta.mojo`、`products/mixer.mojo` | 線形の注意機構（Qwen3.6・Qwen4）、Qwen4の4本枝残差の融合カーネル（`mixer.up_mix`） |

| `models/` | 内容 |
|---|---|
| `families/gemma4.py`、`gpt_oss.py`、`qwen36.py`、`qwen4.py`、`lfm25.py`、`inkling.py` | そのモデルだけのもの。大きさ、層の組み立て、重みの名前 |
| `families/qwen.py` | Qwen3.6とQwen4に共通のもの |
| `__main__.py` | 準備の全体。設計図と重みを、エンジンが読む形で保存する。測って入れ替えるのは `cli/src/prepare/mod.rs` |
| `gguf/file.py`、`forms.py`、`weights.py` | GGUFを読む（誰も読まなかった名前も分かる）、重みの形式（普通の数に戻す、GPUの計算が読む並びにする）、部品が受け取る形にし、設計図と合うかを比べる |
| `graph/sizes.py`、`definition.py`、`whole.py` | どのモデルにも共通の骨組み。大きさ、グラフの入力の名前、層を順に通る道 |
| `graph/modules.py`、`operations.py` | 層の部品、GPUの計算の呼び出し |
| `graph/memories.py` | 層が会話の何を覚えるか（全部・最近の分・決まった大きさ）。エンジンも同じ3つの名前を使う |
| `saving/graph.py`、`about.py` | 設計図を書き出す、エンジンが読む `model.json` を書く |
| `saving/tokens.py`、`sources.py` | 文字の変換に要るものと会話の形を取り出す（系統ごとの違いもここ）、準備に使ったコードを覚える |
| `agreed.py` | `format/` の約束を読み、Mojo用のファイル（`shared/agreed.mojo`、`engine/front/agreed.mojo`）にする |

| `format/` | 内容 |
|---|---|
| `shared.json` | 版、番号で呼ぶものの名前、大きさ |
| `engine.json` | エンジンの設定の名前。変えても、準備したモデルは古くならない |
| `weights.json` | GGUFの重みの形式。番号、大きさ、エキスパートをどの形でGPUに渡すか |
| `families.json` | 対応するモデルの系統。定義の場所、使えるエキスパートの形、準備できないファイルの条件と理由 |
| `lines.txt` | CLIとエンジンの伝言の見本 |
