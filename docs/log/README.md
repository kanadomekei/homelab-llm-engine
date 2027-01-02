# これまでの記録

調べたこと、試したこと、測ったことを、その時のまま残している。今の説明は [design.md](../design.md)、[comparison.md](../comparison.md)、[next.md](../next.md)。

**ファイル名と命令は、書いた時のもの。** 2026-12-26に、フォルダを役割ごとに分け直し、開発環境をDockerからpixiに替えた。12-27、12-29、12-30に、もう一度整理した。

| 記録の中の名前 | 今の場所 |
|---|---|
| `engine/cpu/` | `engine/` |
| `engine/gpu/` | `kernels/` の中の `experts/`、`products/`、`attention/` |
| `experts.mojo`、`lookup.mojo`、`state.mojo`、`join.mojo` | `experts/`（`experts.mojo` は `moe.mojo`） |
| `product.mojo`、`tiles.mojo`（`products/many_tokens.mojo`） | `products/one_token.mojo`、`device/nvidia/product_tile.mojo` |
| `attention.mojo`、`attention_tiles.mojo`（`attention/tiles.mojo`） | `attention/step.mojo`、`device/nvidia/attention_tile.mojo` |
| `products/arch.mojo` | `device/nvidia/instructions.mojo`、`device/__init__.mojo` |
| `kernels/device.mojo`、`kernels/nvidia/` | `kernels/device/`、`kernels/device/nvidia/` |
| `products/weights.mojo`、`products/bytes.mojo` | `shared/forms/`、`device/__init__.mojo` |
| `tests/operations.py` | `tests/operations/` |
| `engine/runtime/model.mojo` | `engine/runtime/prepared.mojo` |
| `expert_cache.linear`、`expert_cache.dense` | `product.linear`、`product.dense` |
| `engine/prepare.py` | `models/__main__.py` |
| `engine/models/`、`models/gemma4.py` など | `models/families/` |
| `engine/borrowed.py`、`modules.py`、`layers.py`、`gguf.py` | `models/graph/`、`models/gguf/` |
| `models/shared/` の `model.py`、`gguf.py`、`tokens.py`、`agreed.py` | `models/graph/`、`models/gguf/`、`models/saving/tokens.py`、`models/agreed.py` |
| `engine/core/` | `engine/runtime/`、`memory/`、`base/`、`text/picking.mojo` |
| `engine/front/server.mojo` | `engine/front/service.mojo`（HTTPは `cli/src/http/front.rs`） |
| `server/` | `cli/` |
| `engine/front/chat.mojo`、`terminal.mojo`、`requests.mojo` | `cli/src/chat/`、`cli/src/http/openai.rs` |
| `engine/text/template.mojo` | `cli/src/template.rs` |
| `engine/runtime/loader.mojo` | `engine/runtime/experts.mojo`、`words.mojo` |
| `tests/run.sh`、`cli/src/checks.rs` | `cli/src/bin/skiff-checks.rs` |
| `cli/src/` の `front.rs`、`openai.rs` | `cli/src/http/` |
| `cli/src/engine.rs` | `cli/src/engine/` の `running.rs`、`process.rs`、`lines.rs` |
| `cli/src/` の `chat.rs`、`terminal.rs`、`client.rs` | `cli/src/chat/` |
| `cli/src/` の `cli.rs`、`models.rs`、`prepared.rs` | `cli/src/prepare/` |
| `models/shared/borrowed.py`、`own.py` | `models/graph/` |
| `models/parts/` の `definition.py`、`layers.py` など | `models/graph/` の `sizes.py`・`definition.py`・`whole.py`、`operations.py` など |
| `tests/` の `make_*.py`、`layers.py`、`plain/`、`working.mojo` | `tools/new_model/`（`working.mojo` は `engine/runtime/measuring.mojo`） |
| `benchmarks/` の `servers.py`、`servers_llama.py`、`llama_server.py` | `tools/measure/`（`llama_server.py` は `tools/`） |
| `tests/test_*.mojo`、`tests/server.py`、`serving.py` など | `tests/engine/`、`tests/server/`（`server.py` は `api.py`） |
| `kernels/delta.mojo`、`kernels/mixer.mojo`、`kernels/experts/state.mojo` | `kernels/attention/delta.mojo`、`kernels/products/mixer.mojo`、`shared/cache_state.mojo` |
| `./llm chat` など | `pixi run chat` など |
| `run.sh`、Pythonの版のエンジン（`engine/*.py`）、OLMoE、`research/`、`support/`、`benchmarks/` と `tests/` のほかのPython | 今はない。Gitの履歴に残っている |

消したものは、最後にあったコミット `0919d65` から取り出せる。例:

```bash
git show 0919d65:engine/engine.py
```

| 記録 | 内容 |
|---|---|
| [second-zero-base.md](second-zero-base.md) | もう一度ゼロから見直した。GPUなしで確かめる仕組み、メモリの計算を1か所に、忘れる順番、安全な準備（2027-01-02） |
| [real-work.md](real-work.md) | OpenCodeで実際の仕事をさせ、使えない道具の呼び出しを直した。どこで待つか、続きの予想の効果。会話の題名の待ちをなくした。長い質問2つが終わらない誤りを直した（2026-12-30、31） |
| [few-tokens.md](few-tokens.md) | 2〜4トークンをまとめる計算が高い原因を測り、注意機構を直した（2026-12-30） |
| [zero-base.md](zero-base.md) | ゼロから見直した案を全部試した。重みの形式を1か所に、2つの答えの交代、新しいAPI、続きの予想の費用（2026-12-30） |
| [cleaning.md](cleaning.md) | MojoとMAXの機能を活かす形に、GPUの処理・エンジン・モデルの定義を整理した。自動の融合も試した（2026-12-29） |
| [structure.md](structure.md) | モデルとGPUを足しやすいように構造を見直した。形式の確認、GPUごとの準備、自動の測定（2026-12-28） |
| [inkling.md](inkling.md) | 6つ目のモデル Inkling 2 Mini（2026-12-28） |
| [max-next.md](max-next.md) | MAXの次の版（27.1の開発版）で試し、壊れた内部用の関数2つを置き換えた（2026-12-27） |
| [review.md](review.md) | コード全体を見直し、不具合4件を直し、置き場所と約束を整理した（2026-12-27） |
| [tools.md](tools.md) | 外の部品と道具を5つ試し、会話の組み立てをminijinjaに替え、点数を付ける道具（lm-eval）を入れた（2026-12-27） |
| [redesign.md](redesign.md) | 会話の記憶、窓口、準備、フォルダーを作り直した（2026-12-26） |
| [qwen4.md](qwen4.md) | Qwen4の答えがllama.cppとずれる原因を調べ、検査の基準を直した（2026-12-26） |
| [feasibility.md](feasibility.md) | ゼロベース改善案 6 件の実現可能性と実測（MAX 26.8 / Mojo 1.3 / RTX 4070） |
| [mojo-only.md](mojo-only.md) | 普段の実行をPythonからMojoへ移した |
| [server.md](server.md) | エンジンの起動、切り替え、停止をするサーバーをRustで作った。長時間の試験 |
| [lfm25.md](lfm25.md) | 5つ目のモデル LFM2.5 と、モデルを足すための道具 |
| [gemma4.md](gemma4.md)、[gpt-oss.md](gpt-oss.md)、[qwen36.md](qwen36.md) | 3つのモデルを動かすまで |
| [olmoe.md](olmoe.md) | 最初に作ったモデル。今のエンジンでは動かない |
| [kernels.md](kernels.md) | GPUの計算を部品に分けた。数トークンずつ計算する費用と、先読みの見積もり |
| [speed.md](speed.md) | エンジンを速くした |
| [experiments.md](experiments.md) | 圧縮、CPUとの分担、予想を試した結果 |
| [max-model.md](max-model.md) | MAXのモデルの定義に自作の部品を入れる試験 |
| [mojo-max.md](mojo-max.md)、[mojo-max-features.md](mojo-max-features.md) | MojoとMAXの調査と、使えそうな機能の一覧 |
| [max.md](max.md) | 測定の注意と、MAXについて分かったこと |
| [llama-cpp.md](llama-cpp.md) | llama.cpp の置き場の設定と、OLMoEのときの比較 |
| [chat-models.md](chat-models.md) | チャット用モデルの比較 |
