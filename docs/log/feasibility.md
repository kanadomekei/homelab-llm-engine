# ゼロベース改善案の実現可能性調査（2026-12-26）

MAX 26.8.0・Mojo 1.3.0・RTX 4070（12GB、`sm_89` / Ada Lovelace）・RAM 32GB・NVMe SSD の手元環境で、ゼロベースで挙げた 6 つの改善案について、**「実際に動くか」「どれくらい効くか」「何が障壁か」**をコードと実測で確かめた記録。

## 結論（優先度と判断）

| # | 案 | 実現性 | 効き目（RTX 4070） | 判断 |
|---|---|---|---|---|
| **6b** | Qwen4 の n-gram 表（`Pairs`）の並列読み込み＋キャッシュ | **◎ すぐできる** | **大**（コールド時 **3.25 ms/tok → 0.3 ms 以下** の見込み） | **最優先**（Qwen4 の 15.7 ms のうち約 2 割がここ） |
| **1b** | Mojo `comptime` による前後処理の融合（Prologue / Epilogue Fusion） | **◎ 確実** | **中〜大**（特に Qwen4 の `Mixer` 80 回分の VRAM 往復削減） | **優先度高** |
| **3** | 小バッチ（2〜8 トークン）専用カーネル ＋ サイズ別 CUDA Graph | **○ 確実（実装は中規模）** | **大**（1→2 トークンで +7.7〜10.4 ms 跳ねる崖を潰せる） | **優先度高**（先読み・同時応答の土台） |
| **4a** | KV キャッシュの FP8（`float8_e4m3fn`）化 | **◎ 確実**（GPU 動作確認済み） | **中**（32K でのエキスパート増は +1〜6 枠。**64K 長文脈化**が本命） | **長文脈重視なら有望** |
| **4b** | 層ごとのエキスパート枠の傾斜配分・層またぎ先読み | **△ 要設計変更** | **中**（層ごとのミス率差を先に測る必要あり） | **計測してから判断** |
| **1a** | MAX の `Fused` trait による自動融合（MOGG） | **△ 内部仕様寄り** | **不明**（公開ドキュメントが空で不安定） | **見送り**（1b の Mojo 自前融合が安全） |
| **2a** | MAX 26.8 同梱のメガカーネル（`mega_mhc` 等）の流用 | **× 不可（B200 前提）** | — | **見送り**（考え方だけ自前の `sm_89` 用に借りる） |
| **5** | `TileTensor` / `Layout` 全面移行・inline PTX 撤去 | **△ 部分的のみ可** | **速度は横ばい〜微減**（[kernels.md](kernels.md) 参照） | **段階的に**（`Workspace` など効く部品から） |
| **6a** | Mojo 1.3 型整理・テキスト処理の Rust 移行 | **◎ 確実** | 保守性向上（速度変化はほぼなし） | **機能追加のついでに少しずつ** |

---

## 各案の検証結果

### 1. VRAM 往復の解消（融合）
#### 1a. MAX 26.8 の `Fused` trait（MOGG 自動融合）
- **調べたこと**: 手元の `.pixi/envs/default/lib/mojo/extensibility.mojoc` を `mojo doc` で確認した。
- **分かったこと**:
  - `extensibility.tensor_arg_traits` に `Fused`・`Loadable`・`Storable`、`extensibility.managed_tensor_slice` に `InputFusion`・`OutputFusion` が存在する。
  - ただし公開ドキュメント（description）が空であり、主に MAX 内部の `@register_internal` / MOGG パス向け。外部の `@extensibility.register` で量子化行列積（`product.linear` 等）と自由に融合させる使い方は公式に安定保証されていない。
  - 一方、同じ `extensibility.workspace.Workspace` は明確に文書化されており、`workspace_size` を返せば一時領域（今の `whole` や `asked`）をグラフのダミー出力にしなくて済む。これはすぐ使える。
- **追記（2026-12-29）**: 実際に作って試した。外部の部品でも動くが、速さかVRAMのどちらかが悪くなったので、使っていない（[記録](cleaning.md)）。
- **判断**: MOGG の自動融合に頼るのは見送り。一時領域の整理に `Workspace` を使うのは有効。

#### 1b. Mojo `comptime` による Prologue / Epilogue 融合（自前）
- **調べたこと**: `models/qwen4.py` の `Mixer` と `kernels/products/linear.mojo` / `one_token.mojo` の構造を確認。
- **分かったこと**:
  - Qwen4 は 40 層 × 2 回 ＝ 80 回の `Mixer` を通る。1 回の `Mixer` で `normed` → `down` → `silu` → `up` → `mixture` → `spread` が別々のカーネルで動き、毎回 `[tokens, 8192]` を VRAM に読み書きしている。
  - いまの `kernels/products/weights.mojo` が量子化形式を `trait` で差し替えているのと同じ手法で、行列積の前後処理（RMSNorm、SiLU、ゲート掛け算、残差加算）を `comptime` パラメータ／`trait` で差し込むことは、完全に公開 API の範囲で確実に実装できる。
- **判断**: **実現性 ◎**。Qwen4 の高速化に直結する。

---

### 2. メガカーネル化（`mega_mhc` / `mega_ffn` / `engram` / `sparse_attn`）
- **調べたこと**: MAX 26.8 に同梱されている `.pixi/envs/default/lib/mojo/mega_*.mojoc`、`engram.mojoc`、`sparse_attn.mojoc` の仕様を `mojo doc` で確認。
- **分かったこと**:
  - `mega_mhc`: **B200（Blackwell `sm_100`）専用**の融合カーネルで、それ以外の GPU（RTX 4070 の `sm_89`）は単純な `fallback` に落ちる。
  - `sparse_attn`: Blackwell の TMEM（Tensor Memory）前提。
  - `mega_ffn`: Hopper / Blackwell の PDL（Programmatic Dependent Launch）前提の L1+L2 単一カーネル。
  - `engram`: 1 層目と 14 層目の 24 ヘッドを MXFP8 に集める専用設計で、Qwen4 の SSD 上の `IQ4_NL` とは形が違う。
- **判断**: **同梱カーネルの直接流用は不可**。ただし「1 トークン時に複数サブレイヤーを 1 回のカーネル起動に押し込む」という考え方自体は、RTX 4070（`sm_89`）向けに Mojo で小さく自作できる（案 1b の延長として `Mixer` 1 ブロックを 1 カーネル化するのが現実的）。

---

### 3. 小バッチ（2〜8 トークン）専用カーネル ＋ サイズ別 CUDA Graph
- **調べたこと**: [kernels.md](kernels.md) の実測値と、`engine/engine.mojo`・`engine/max_c.mojo` の `M_captureModelSync` 呼び出しを確認。
- **分かったこと**:
  - [kernels.md](kernels.md) の実測では、1 トークンから 2 トークンに増やしただけで時間が急増する崖がある:
    - gpt-oss: `7.5 ms → 11.4 ms`
    - Gemma 4: `7.8 ms → 18.2 ms`（+10.4 ms）
    - Qwen3.6: `9.9 ms → 17.6 ms`（+7.7 ms）
  - 原因は 2 つ:
    1. `rows == 1` だけ CUDA Graph 記録・再生を使い、`rows >= 2` は毎回 1,000 個以上のカーネルを CPU から起動している。
    2. `rows == 1` は GEMV（`one_token.mojo`）だが、`rows == 2` でいきなり 64 行タイルの Tensor Core（`many_tokens.mojo`）に切り替わり、64 行中 62 行が空回りしている。
  - MAX の C API `M_captureModelSync` は引数に `key: UInt64`（現在は `[1]` 固定）を取っており、**同じ `graph.mef` のまま `key = 1, 2, 4, 8` をそれぞれ記録・再生する**設計に対応している。
- **判断**: **実現性 ○・効果大**。`rows = 2〜8` 向けに 1 回の重み読み込みを複数トークンで使い回す小バッチカーネル＋サイズ別 CUDA Graph を作れば、2〜4 トークンのコストを 1 トークンに近づけられ、投機的デコード（MTP / N-gram）や同時リクエスト処理が実用域に入る。

---

### 4. VRAM キャッシュの高度化（FP8 KV・動的スロット配分・層またぎ先読み）
#### 4a. KV キャッシュの FP8（`float8_e4m3fn`）化
- **調べたこと**:
  1. RTX 4070（`sm_89`）上で Mojo 1.3 の `DType.float8_e4m3fn` を使う GPU カーネルを実行テスト → **正常動作（`0.5 1.5 2.5 3.5`）**。
  2. 準備済みモデルの `model.json` から、32,768 トークン時の KV キャッシュ量とエキスパート 1 枠あたりの VRAM を厳密に計算した:

| モデル | KV@32K（BF16） | 半減で空く VRAM | エキスパート 1 枠（全層） | 増える枠数 |
|---|---|---|---|---|
| Qwen3.6-35B-A3B | 671 MB | 335 MB | 70.8 MB | **+4.7 枠**（/256） |
| Qwen4-35B-A3B | 839 MB | 419 MB | 70.8 MB | **+5.9 枠**（/256） |
| Gemma 4 26B-A4B | 1,300 MB | 650 MB | 100.4 MB | **+6.5 枠**（/128） |
| gpt-oss-20b | 859 MB | 429 MB | 335.9 MB | **+1.2 枠**（/32） |

- **分かったこと**:
  - 32K 文脈のままエキスパート枠を増やす効果は控えめ（+1〜6 枠、ヒット率への寄与は 1〜2% 程度）。
  - 本命の利点は、**同じ VRAM で文脈上限を 32K → 64K へ倍増できること**と、長い文脈での注意機構のメモリ帯域を半減できること。
  - `attention/turn.mojo` と `attention/tiles.mojo` に `trait` を入れれば BF16 / FP8 をゼロコストで切り替えられる。精度低下（特に `answers` テストの一致率）の検証が必要。
- **判断**: **実現性 ◎**。長文脈（64K）を使いたいとき、または Gemma 4 のさらなる最適化として有効。

#### 4b. 層ごとのスロット傾斜配分・層またぎ先読み
- **分かったこと**:
  - 現在のグラフは全層共通のシンボル次元 `slots` を使っているため、層ごとに違うスロット数にするには、① 層ごとの次元を別シンボルにするか、② 1 つの大きな共有プールを全層で使う設計に変える必要がある。
  - 層またぎ先読み（層 `L` の途中で層 `L+1` のルーターを予想する）は、残差の変化量が大きい層では予測が外れて逆に PCIe 帯域を浪費するリスクがある。
- **判断**: **実装前に計測が必要**。まず既存の `state` カウンタから「層ごとのミス率」を出力し、層間の偏りが本当に大きいかを測ってから着手する。

---

### 5. `TileTensor` / `Layout` とハードウェア抽象化（inline PTX からの脱却）
- **調べたこと**: [kernels.md](kernels.md) の過去の試作結果と MAX 26.8 の `layout` / `structured_kernels` を確認。
- **分かったこと**:
  - MAX の `Structured Mojo Kernels` は Hopper / Blackwell（TMA・TMEM）前提で、RTX 4070（`sm_89`）の 8bit 整数 Tensor Core にはそのまま使えない（`layout.tensor_core.TensorCore` も NVIDIA では浮動小数点のみ）。
  - 全部を部品分割した試作ではコード行数が 259 行 → 458 行に増え、速度は横ばい〜+2% 遅くなった（[kernels.md](kernels.md)）。
- **判断**: RTX 4070 専用の今、全面書き換えは費用対効果が低い。**重み形式の `trait`（実装済み）を維持しつつ、新 GPU（RTX 50xx や AMD 等）を実際に手に入れたタイミングで内側の積和命令だけ `comptime if` で分岐する**のが現実的。

---

### 6. ランタイムと責務の洗練（Qwen4 の `Pairs` SSD 読み込み・Mojo 1.3・Rust 移行）
#### 6b. Qwen4 の n-gram 表（`Pairs`）の SSD 読み込み（今回の最大の発見）
- **測ったこと**: `Qwen4-35B-A3B-Q4_K-00002-of-00003.gguf` の `per_layer_token_embd.weight`（11.5 GB、`IQ4_NL`、1 行 72 バイト）に対し、1 トークン分（ランダムな 16 行）の `pread` を 100 トークン分計測した。
- **実測結果**:
  - **コールド（OS ページキャッシュなし）: `3.252 ms / token`**（16 回を直列実行、1 回約 200 µs）
  - **ウォーム（OS ページキャッシュあり）: `0.044 ms / token`**（約 74 倍速い）
- **意味すること**:
  - さきほど測った Qwen4 の生成速度 **15.7 ms/tok** のうち、**最大 3.25 ms（20% 超）が、GPU の計算ではなく CPU 側の「16 回直列の `pread64`」の待ち時間**になっている（Qwen3.6 の 11〜12 ms との差 4 ms の大部分を説明できる）。
  - しかもプロンプト読み込み時（例: 2,048 トークン ＝ 32,768 回の直列 `pread64`）は、キャッシュにない行が多いと数秒単位で足止めされる。
  - NVMe SSD は並列アクセス（キュー深度 16）に極めて強いため、**16 行の読み込みをスレッド並列（または `io_uring`）にする＋頻出 n-gram の小さなキャッシュを置く**だけで、コールド時でも 0.3〜0.5 ms 程度まで縮められる見込み。
- **判断**: **実現性 ◎・最優先**。最小の手間で Qwen4 が目に見えて速くなる。

#### 6a. Mojo 1.3 型機能（`enum` / `union` / `guard`）と Rust サーバーへの責務移行
- **調べたこと**: 手元環境は `Mojo 1.3.0 (421b1046)`、`server/` は Rust 1.100 で稼働中。
- **判断**: 機能的な障壁はゼロ。ただし単独で速度は変わらないため、既存のコードが安定している部分は無理に書き直さず、新しい機能や修正を入れる箇所から順次取り入れるのがよい。
