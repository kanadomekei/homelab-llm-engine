# MojoとMAXの調査（2026-12-24）

今使っているのは MAX 26.8.0 と Mojo 1.3.0（どちらも2026年12月17日公開、調べた時点の最新安定版）。公式の資料と、手元のイメージの中身を調べた。
「確認」は手元で動かした、または中身を読んだもの、「資料」は公式の記述。

使えそうな機能の一覧と優先順位は [mojo-max-features.md](mojo-max-features.md)。

## 役割の違い
| | 何をするもの | この実装での使い方 |
|---|---|---|
| **Mojo** | GPUやCPUの計算を書く言語 | エキスパートの置き場、4bitの掛け算、注意機構（`engine/gpu/`、約1,200行） |
| **MAXのグラフ** | 計算の部品をつなぎ、まとめてコンパイルする | モデルの層（`engine/models/`、`engine/layers.py`） |
| **MAXのエンジンとドライバー** | コンパイル済みの計算を動かし、GPUのメモリを扱う | `InferenceSession`、`Buffer`、`Model.capture` / `replay` |
| **MAXのモデル集とサーバー** | 完成したモデルと、OpenAI互換のAPI | 使っていない |

## Mojo
- 1.0は2026年8月11日。1.xの変更は主に追加と説明されているが、壊れる変更もありうる（資料）。実際に1.3でも、`find()` が見つからないときに返す値が変わるなど、互換性のない変更がある。
- コンパイラも含めてオープンソース（2026年8月18日、Apache 2.0 with LLVM Exceptions）。
- GPUの書き方はCUDAに近い。ブロックとスレッドを自分で決め、共有メモリと同期を使う。違うのは、型やビット数を `comptime` の引数にして、1つのコードから何種類ものGPUの処理を作れること。
- 用意されていない命令は、PTX（NVIDIAのGPUの命令）を直接書ける。`dp4a`（8bitの整数4組の掛け算）で確認。
- ロードマップの今の段階は「システムのアプリを書くための機能」。1.3で、場合分けの型（`enum`、`union`）が入った。非同期処理は作業中。クラスなど、Pythonらしい機能は未着手で、Pythonを完全に含む言語になるかは決まっていない。
- 開発の道具（デバッガー、エディターの支援、試験）は、まだ作業中とされている。

## MAX
**モデルの書き方が切り替わる途中**
- 26.8から、PyTorchに近い書き方（`max.nn`、`max.tensor`、`max.functional`）が標準になった。1つずつすぐ実行して中身を確かめる動かし方もできる。
- 古い層の部品 `max.nn.legacy` は、次の27.1で削除される。**この実装は使っていない**（確認）。
- この実装が使う `max.graph` は残る。26.8の変更点と27.1の開発版のどちらにも、削除の予定は書かれていない。
- 27.1の開発版で消えるのは `ManagedTensorSlice`、`TileTensor.ptr` など。この実装の新しい書き方（`Some[Input & Tensor]`、`unsafe_ptr()`）は、そのまま使えるはず（試していない）。

**この実装で壊れやすい所**

| 使っているもの | 心配な点 | 対策 |
|---|---|---|
| `max.nn._graph_ops` の `moe_create_indices`、`moe_finalize` | 名前が `_` で始まる内部用の部品 | `max.nn.kernels` に同じ名前のものがある。移すか、自分のMojoの処理に含める |
| `max._core.driver` の `Usage` | 同じく内部用 | 公開の `max.driver.Usage` に替える |
| `Model.capture` / `replay` | 説明はあるが、リリースノートに載らない | 使わない動かし方（`replays = False`）を残してある |

**使わずに自作している部品のうち、MAXにあるもの**（中身を確認、動かしてはいない）
- 単語の選び方: 温度、top-k、top-p、min-p、繰り返しの抑制（`max.pipelines.sampling`）。ただし、中で `max.nn.legacy` を使っている。
- Gemma 4の実装、ツールの呼び出しの読み取り、画像と動画の入力（`max.pipelines.architectures.gemma4`）。
- KVキャッシュの管理と、前の会話の使い回し（`max.pipelines.kv_cache`、`--enable-prefix-caching`）。
- OpenAI互換のサーバー（`max serve`）。自分のモデルも `--custom-architectures` で登録できる。

**MAXにないもの**: エキスパートをRAMに置いて出し入れする機能は、手元の26.8のPythonコードにも、26.8と27.1開発版の変更点にも見つからなかった。`--hisparse-offload` はあるが、KVキャッシュ用で、対象はGLM-5.xとDeepSeek-V3.2。MAXのGemma 4が受け付ける重みは16bitとNVFP4などで、GGUFのQ4_0は入っていない。**VRAMより大きなモデルを動かす部分は、自作する意味がある。**

**サーバー**: 26.8からRust製の新しいエンジン（ベータ）が標準で、対応しない設定ではPython製に切り替わる。古いエンジンは2027年の初めに削除の予定。

## ライセンス
（法律の専門家の判断ではない）

| 対象 | ライセンス |
|---|---|
| Mojo、MAXの計算の部品（Mojo）、PythonのAPI、モデル集 | Apache 2.0 with LLVM Exceptions |
| グラフのコンパイラ、実行部分、配布されているMAXのバイナリ | MAX License（ソースは公開、2026年10月22日から） |

- どのハードウェアでも無料で使え、台数の制限もない。その上に作ったものは、自分で決めたライセンスで公開できる。
- MAX Licenseの部分を改造したソースは、本家へ変更を送る目的以外では配れない。
- **MAXをAIへの入力にして、MAXの代わりになるものを作ることは禁止。** この実装はMAXの上で動くもので、参考にしたのもApache 2.0の部分なので、当てはまらないと見ている。将来MAX自体を置き換えるなら、MAX Licenseの部分をAIに読ませない。
- 使用状況が送られることがある。`run.sh` は送信を止める設定にし、ネットワークも切っている。

## 会社の状況
- 2026年7月29日にQualcommが買収を終えた（報道）。NVIDIAとAMDへの対応は続けるとしているが、期限のある約束は見つからなかった。
- RTX 40シリーズは[対応表](https://max.modular.com/gpu/hardware-compatibility/)に載っている（ドライバー580以降。手元は580.178.04）。ただし、日常的に検証しているとされるのはB200とMI355Xで、標準の部品が全部動くとは限らない。
- MAXは約1か月ごとに新しい版が出る。

## この実装の方針
1. **MAXの上に作り続ける。** 自作するのは、置き場、4bitの計算、記憶の管理、サーバー。コンパイルとGPUの基本の操作はMAXに任せる。
2. **複数のモデルに対応できる形にする。** 3つに分ける: モデルの定義（MAXのモデル集から借りる）、差し替える自作の部品（置き場、4bitの計算、注意機構）、共通の部品（単語の選び方、会話の記憶、サーバー）。今の `max.graph` から新しい書き方へ移すかは、Gemma 4で小さく試し、答えと速さを比べてから決める。
3. **サーバーは小さく自作する。** 会話は1つずつでよく、`max serve` に置き場を組み込むより単純になる見込み。`max serve` は切り替えの途中でもある。
4. **版は26.8.0に固定し、上げる時期は自分で決める。** 上げるときは、今ある試験を全部通す。
5. 内部用の部品への依存を減らす（上の表）。

## 学ぶための資料
- [Build and serve an LLM with MAX](https://llm.modular.com/): 小さなモデルを一から作る公式の本。KVキャッシュ、Mojoの部品、サーバーまで扱う。
- [Mojo GPU Puzzles](https://puzzles.modular.com/): GPUの考え方を学ぶ34問。
- [独自の部品の作り方](https://max.modular.com/develop/build-custom-ops/)
- この実装で読む順番: `engine/layers.py`（部品をつなぐ）→ `engine/gpu/attention.mojo`（GPUの処理の基本）→ `engine/gpu/lookup.mojo`（置き場）→ `engine/gpu/product.mojo`（掛け算）→ `engine/gpu/experts.mojo`（2つを重ねる）

## 出典
[Mojo 1.0](https://www.modular.com/blog/modular-26-5-mojo-1-0-is-here)、[Mojo 1.3](https://mojolang.org/releases/v1.3.0/)、[Mojoのロードマップ](https://mojolang.org/docs/roadmap)、[Mojoの公開](https://www.modular.com/blog/mojo-open-source)、
[MAX 26.8の紹介](https://www.modular.com/blog/max-26-8-20-new-models-across-13-architectures-and-mojo-1-3-sum-types)、[26.8の変更点](https://max.modular.com/releases/v26.8/)、[27.1の開発版](https://max.modular.com/releases/nightly/)、[max serve](https://max.modular.com/stable/cli/serve/)、
[MAXのライセンスの説明](https://www.modular.com/blog/max-license)、[条文](https://www.modular.com/legal/max-mojo-license)、[必要条件](https://max.modular.com/system-requirements/)、[買収の報道](https://www.storagereview.com/news/qualcomm-closes-modular-deal-buying-a-cuda-independent-path-for-its-data-center-silicon)
