# 推論エンジンに使えそうなMojoとMAXの機能（2026-12-24）

MAX 26.8.0 と Mojo 1.3.0。MojoとMAXの全体の説明は [mojo-max.md](mojo-max.md)。

**2026-12-25追記**: この後、行列専用の回路、モデル集、独自の部品の差し込み、窓の狭い層の記憶、前の会話の使い回し、会話をRAMへ逃がすこと、確率で選ぶこと、道具の呼び出し、決まった形の出力は、全部使うか自作した。今の使い方は [design.md](../design.md)。下の表は調べた時点のもの。

- **動**: 手元のRTX 4070で小さな試験をして動いた。**使用中**: この実装がもう使っている。**読**: 中身か説明を読んだだけで、動かしていない。
- 優先: **A** = 早めに試す、**B** = 会話で使う段階で要る、**C** = その後、**–** = 今は要らない。

## いちばんの発見: 4bitの掛け算
GPUには行列の掛け算専用の回路（tensor core）がある。この実装は使っていない（`dp4a` という普通の命令で計算している）。MAXには、GGUFのQ4_0をtensor coreで計算する部品が入っていた（`quantization.qmatmul_gpu`、Mojoから直接呼ぶ）。

普通の行列（2,816 → 8,192）の計算:

| | 512トークンまとめて | 1トークン | 誤差（512 / 1トークン） |
|---|---|---|---|
| 今の自作の部品 | 1.22ms | **0.05ms** | 0.56% / 0.18% |
| MAXの部品（Q4_0、tensor core） | **0.47ms** | 0.16ms | **0.16%** / 0.16% |
| 参考: 16bitのままの掛け算 | 0.51ms | – | – |

`research/compute/int4_ours.py` と `int4_tensor_cores.mojo` で、続けて測定（ランダムな重み。自作はGPUの時計での中央値、MAXは200回続けた平均）。

- **まとめて読むときはMAXが約2.6倍速く、1トークンずつ書くときは自作が約3倍速い。** 全部を置き換えるのではなく、長い入力を読むときだけtensor coreを使うのがよい。
- 重みを決まった順に並べ替えておく必要がある（大きさは変わらない。並べ替えの部品も入っている）。両方を使い分けるには、自作の部品も同じ並びを読めるようにするか、重みを2組持つことになる。
- エキスパートにはそのまま使えない。この部品は行列1つ用で、エキスパートの計算は、トークンごとに違う行列を選ぶ。同じやり方を自作の部品に入れることになる。
- モデル全体で何倍になるかは未測定。入力を読む時間の約4割は重みを運ぶ時間（見積もり）で、そこは変わらない。
- Pythonの `ops.qmatmul` のQ4_0は、GPUでは異常終了した。

## 1. 計算の部品
| 機能 | 使い道 | 確認 | 優先 |
|---|---|---|---|
| tensor core（`layout.tensor_core.TensorCore`、`max.gpu.compute.mma`） | 4bitの掛け算、注意機構 | 動 | **A** |
| `quantization.qmatmul_gpu` | 普通の行列のQ4_0の掛け算 | 動 | **A** |
| `grouped_matmul_weight_only` | エキスパートごとの掛け算。形式はNVFP4とMXFP8で、Q4_0は使えない。その形式で配られるモデル向け | 読 | C |
| `flash_attention_gpu` など | 自作の注意機構との速さ比べ | 読 | C |
| `moe_create_indices`、`moe_finalize` | トークンをエキスパートごとに並べる | 使用をやめた（[理由](max-next.md)） | – |
| `RotaryEmbedding`、`RMSNorm`、`Linear` など（`max.nn`） | 新しいモデルを作るときの部品 | 読 | **A** |

## 2. GPUのメモリと重みの転送
| 機能 | 使い道 | 確認 | 優先 |
|---|---|---|---|
| 固定したRAM（`Usage.STAGING`） | エキスパートの置き場 | 使用中 | – |
| `DeviceQueue`（2本目の列） | 計算と転送を同時に進める。256MBを運んで10.4GB/s | 動 | – |
| `CompletionFlag`、`wait_host_value` | CPUの作業が終わるまでGPUだけを待たせる。CPUとの共同作業（Strata方式）の土台 | 研究で使用 | C |
| `Buffer.mmap`、`_ChunkedStagingRegion` | 重みを速く読み込む、大きなRAMを分けて固定する。後者は内部用 | 読 | C |
| `memory_manager_stats` | VRAMの最大使用量を知り、置き場の数を自動で決める | 読 | B |

## 3. グラフのコンパイルと実行
| 機能 | 使い道 | 確認 | 優先 |
|---|---|---|---|
| `Model.capture` / `replay` | 1トークンずつ書く処理の短縮 | 使用中 | – |
| `Module.compile(custom_extensions=…)` | **新しい書き方のモデルに、自作のMojoの部品を入れる** | 読 | **A** |
| 部品の自動の合成（fusion）と `kernel_summaries` | つながった計算を1つにまとめる。まとまったかを見られる | 動 | B |
| `export_mef`、`compile_async` | コンパイル結果を保存して起動を速くする、裏でコンパイルする | 保存は動 | B |
| `as_subgraph`（`max.tensor`） | 同じ形の層を1回だけコンパイルする | 読 | C |
| `ops.cond`、`ops.while_loop` | グラフの中の分岐と繰り返し。繰り返しの中では、書き換えるメモリ（置き場や会話の記憶）を使えない | 読 | – |

## 4. 複数のモデルに対応する
| 機能 | 使い道 | 確認 | 優先 |
|---|---|---|---|
| モデル集（`max.pipelines.architectures`） | モデルの定義を借りる。Gemma 4では `Gemma4MoE` が差し替えの候補 | 読 | **A** |
| 重みの名前の変換、`load_gguf`、`load_safetensors` | ファイルごとの違いを吸収する | 読 | **A** |
| 1つずつすぐ実行する動かし方（`max.tensor`） | 新しいモデルの途中の値を、正解と比べる | 読 | B |
| `--custom-architectures` | 自分のモデルを `max serve` に登録する | 読 | C |

## 5. 会話とサーバー
| 機能 | 使い道 | 確認 | 優先 |
|---|---|---|---|
| `topk_fused_sampling` | 温度、top-k、top-p、min-pで次の単語を選ぶ。26万語で0.07ms。内部用の部品 | 動 | **B** |
| `apply_penalties_to_logits` | 同じ言葉の繰り返しを抑える | 読 | B |
| 窓の狭い層の記憶（`sliding_window`） | Gemma 4は30層中25層が直近1,024トークンしか見ない。古い分を捨てれば、長い会話でもVRAMがほとんど増えない | 読 | **B** |
| 前の会話の使い回し（prefix caching） | 会話の続きを、最初から読み直さない | 読 | **B** |
| ツールの呼び出しと「考える部分」の読み取り | Gemma 4用がある。OpenCodeで使う段階 | 読 | B |
| 形の決まった出力（`apply_packed_bitmask`、xgrammar） | 正しいJSONだけを出させる | 読 | C |
| 先読み（speculative decoding） | 小さなモデルが先に数語を予想し、まとめて確かめる。Gemma 4用の補助モデルがある。VRAMが減り、一度に要るエキスパートが増えるので、速くなるかは不明 | 読 | C |
| 会話の記憶をRAMやディスクへ逃がす（tier connector） | 複数の会話を切り替える | 読 | C |

## 6. 測定と不具合の調査
| 機能 | 使い道 | 確認 | 優先 |
|---|---|---|---|
| `DeviceEvent(enable_timing=True)` | GPUの中での時間を直接測る | 動 | **A** |
| `begin_launch_trace` / `take_launch_trace` | GPUで動いた処理の一覧 | 動 | **A** |
| `nan_check`、`uninitialized_read_check`、`assert_level` | 計算の間違いを自動で見つける | 読 | B |
| `max.profiler`、Mojoの `profiling_range` | 時間の流れを図で見る | 読 | C |
| `max benchmark` | サーバーの速さを測る | 読 | C |

## 7. Mojoの言語
| 機能 | 使い道 | 確認 | 優先 |
|---|---|---|---|
| `comptime` の引数と条件 | **1つのコードから、4bit・8bit・16bitやモデルごとの大きさの処理を作る** | 使用中 | **A** |
| `TileTensor`、`layout` | 形を型に持つ配列。形の間違いをコンパイル時に見つける | 動 | **A** |
| `trait` | 重みの形式を差し替えられる部品にする | 読 | **A** |
| 命令の直接の記述（PTX） | 用意されていないGPUの命令を使う | 使用中 | – |
| `max.gpu` の `warp`、`block`、`sync` | スレッド間の合計や受け渡し | 使用中 | – |
| CPUの並列処理と `SIMD` | CPUとの共同作業（前の研究ではC言語で書いた部分） | 読 | C |
| `std.testing`、`std.benchmark` | 部品だけの試験と測定 | 読 | B |
| 非同期の読み書き（`io_uring`） | SSDから重みを直接読む。内部用で、公開された使い方はない | 読 | C |

## 今は要らないもの
複数のGPU（`comm`、`shmem`、expert parallel）、AMDとApple専用の部品、新しい世代のデータセンター用GPUの命令（TMA、`tcgen05`）、LoRA、画像・音声・動画の生成、HiSparse（GLMとDeepSeek用）。

## 使う順番の案
1. **小さく試す**: MAXのGemma 4の定義に、自作の置き場を入れる。答えと速さを今の実装と比べる。
2. 並行できる改善: 長い入力を読むときの4bitの掛け算をtensor coreにする。まず普通の行列、次にエキスパート。
3. 会話: 単語の選び方、会話の続き、窓の狭い層の記憶、小さなサーバー。
4. 2つ目のモデル。
5. ツールの呼び出し、先読み、CPUとの共同作業。
