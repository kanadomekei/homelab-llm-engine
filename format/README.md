# 3つの言語の約束事

Python（`models/`）、Mojo（`engine/`、`kernels/`）、Rust（`cli/`）が同じ意味で使うものを、ここで1回だけ決める。

- `shared.json`: 準備したモデルの版（`prepared`。ファイルの形を変えたら1つ増やす）、番号で呼ぶものの名前（並び順がその番号）、大きさ、GPUの計算が読む重みの形と16個ぶんのバイト数（`kernel_forms`）、ハッシュの見本。
- `engine.json`: エンジンの設定の名前（`settings`）。準備したモデルとは関係がないので、分けてある。`shared.json` を変えると、準備したモデルは全部古くなる。
- `weights.json`: GGUFの重みの形式。GGUFの番号（`gguf`）、1ブロックの重みの数とバイト数、エキスパートに使うときにGPUの計算が読む形（`experts`。`shared.json` の `kernel_forms` のどれか）。
- `families.json`: 対応するモデルの系統。名前はGGUFの `general.architecture`。`models/families/` のどの定義か（`definition`）、エキスパートに使える形（`experts`）、エキスパートがなくても動くか（`without_experts`）、定義がまだ扱えないファイルの条件と理由（`refused`。`numbers` は0でなければ断る数、`matrices` は `form` の形式でなければ断る行列。`if` があれば、その行列が `form` のときだけ調べる）。モデルの系統を足すときは、ここに1行足す。
- `lines.txt`: CLIとエンジンの間を行き来する行の見本。`>` はエンジンへ、`<` はエンジンから。それぞれの意味は `engine/front/service.mojo` にある。

重みの形式は、Mojoでは `shared/forms/` の型が同じ数を自分で持つ。`format/` と同じかどうかは、検査（`format`）が比べる。

PythonとRustはこのファイルを読んで使う。Mojoはコンパイル中にファイルを読めないので、`pixi run agree` がここから `shared/agreed.mojo` と `engine/front/agreed.mojo` を作る（書き換えたら実行する。`pixi run check` が、同じかどうかを見る）。
