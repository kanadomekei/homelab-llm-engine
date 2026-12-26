# 外の部品と道具を試した（2026-12-27）

自作の部分の代わりになるものと、エンジンを調べる道具を5つ、本体の外で試した。**入れたのはminijinjaだけ。**

| もの | 版 | 役目 | 結果 |
|---|---|---|---|
| [minijinja](https://github.com/mitsuhiko/minijinja) | 3.1.0（Apache-2.0） | 会話を、モデルが学習した形の1つの文章に組み立てる | **入れた** |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | 0.4.13（MIT） | 問題を解かせて点数を付ける | 窓口にそのままつながる。まだ入れていない |
| [llguidance](https://github.com/guidance-ai/llguidance) | 1.11.0（MIT） | 決まった形（JSON）に合う言葉だけに絞る | 使える。複雑な形が必要になったら |
| [tokenizers](https://github.com/huggingface/tokenizers) | 1.0.1（Apache-2.0） | 文字とトークンの変換 | 使える。1.0は2026-12-15に出たばかりなので、落ち着いてから |
| NVIDIA Nsight Systems | 2022.4（Ubuntuのもの） | GPUとCPUの動きを時間の図で見る | この版では使えない。新しい版が要る |

## minijinja
自作の `template.mojo`（751行）をなくした。前は、準備のときにひな形を木に変えて、エンジンがそれを実行していた。今はひな形を文字のまま `chat.json` に置き、Rustが組み立てる。エンジンに届くのは1つの文章だけなので、エンジンは会話の形を知らない。

- 251個の依頼を3つのモデル（Gemma 4、gpt-oss、Qwen3.6）で前と比べ、トークンも設定も1つも違わない。違うのは、断る理由の言い回し4件だけ。
- ひな形はPython用なので、足りない所を足した（`cli/src/template.rs`）: 日付、エラー、Pythonと同じ空白のJSON、送られたとおりの小数。
- **本家のJinja2と違う所が1つ:** `none is iterable` がminijinjaでは真になる。LFM2.5のひな形が、これで値を `None` でなく `null` と書いた。判定を差し替えた。
- `{% generation %}` は学習用の印で、minijinjaは知らない。準備のときに、何もしない印に替える。
- 会話が長くなって古いやり取りを忘れる処理は、CLIが1つずつ減らして聞き直す形になった。

## lm-evaluation-harness
`local-chat-completions` で、窓口の `/v1/chat/completions` につなぐ。算数の文章題 `gsm8k_cot_zeroshot` の最初の25問、`temperature` 0:

| モデル | 正解 | 時間（起動を含む） |
|---|---|---|
| Gemma 4 | 84% | 77秒 |
| gpt-oss | 88% | 123秒 |

25問では誤差が±7ポイントあるので、モデルの優劣は言えない。見るのは `flexible-extract` の行。もう一方の `strict-match` は答えの書き方まで決まっているので、0%になる。Pythonの部品が71個、約600MB付いてくるので、入れるなら本体とは別の環境にする。

## llguidance
検査の見本 `forms.json` の16個と比べた。形に合うかを見る9個のうち8個は、140問中138問以上が同じ判定だった。残りの1個（113問）は、`type` のない `minLength` を文字以外にも当てはめるかの解釈の違い。今の自作が断る7個のうち4個は、llguidanceなら使える。語彙20万個の絞り込みは、普通は0.014ミリ秒、最大1.7ミリ秒。

言葉を選ぶのはMojoなので、入れるなら1語ごとのやりとりの方法を決める必要がある。C言語用の入口があるが、試していない。

## tokenizers
5つのモデルの222個の文章で、記録と全部同じ。毎秒900万〜1,400万トークンで、今のMojo（480万〜1,190万）の1.1〜2倍。2,000トークンの変換は今でも0.5ミリ秒以下なので、速さでは得にならない。GGUFから `tokenizer.json` を作る処理が要る。

## Nsight Systems
CPUからの呼び出しは18,311件取れたが、GPUの計算は9件しか記録されず、読み込むときにもエラーが出た（ドライバー 580.178）。新しい版はUbuntuのものとは別に、NVIDIAから入れる。
