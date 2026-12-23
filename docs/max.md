# 測定の注意とMAXについて分かったこと

## 測定と実行の注意
- 速度は、CPUを大きく使う別の計算を動かしたまま測った。空いているPCでは変わる可能性がある。
- 重みをHDDから読む環境では、スワップに落ちると極端に遅くなる。大きな処理には `MemorySwapMax=0` を付ける。
- エンジンは、GPUを1.9GB使う別のプログラムと同居できた。

## MAX 26.8.0 で分かったこと
Pythonの中身はイメージ内の `/opt/venv/lib/python3.12/site-packages/max`、Mojoの中身は GitHub の modular/modular、タグ `max/v26.8.0`。

**固定RAM**
- グラフでは**CPUの入力**として宣言する（GPUの入力だと拒否される）。GPUの処理からそのまま読める。
- 最初の要求が大きいと、MAXが何倍も確保する（1.6GBの要求で10GB超）。`engine/cache.py` の `pinned()` が先に1MB確保して避ける。

**グラフと独自処理**
- バッファを書き換える処理は `ops.inplace_custom`。`BufferValue` が1つ以上必要。
- `ops.buffer_load` は中身を全部コピーする。置き場（1層約470MB）には使わない。
- 書き換え可能なバッファは標準の行列計算に渡せない。独自処理から同じ内部関数を呼べば使える（例: `research/compute/kernels/grouped.mojo`）。
- 実行結果のBufferを持ち続けると、その回の作業領域（約4.6MB）ごと残る。すぐ写して手放す。
- KVキャッシュは0で初期化する。未使用部分がNaNだと、重み0でも結果がNaNになる。

**測定**
- 短い処理だけだとGPUのクロックが上がらず（570MHzなど）、遅く出る。速度は全16層を続けて動かして測る（2.8GHz）。
- コンパイル結果は `.max-cache/` に残る。消すと次の起動が約1分延びる。

**その他**
- OLMoEの `config.json` に `rms_norm_eps` がない。transformersの既定値1e-5を使う。
