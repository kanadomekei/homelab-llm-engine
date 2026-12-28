# 3つの言語の約束事

Python（`models/`）、Mojo（`engine/`、`kernels/`）、Rust（`cli/`）が同じ意味で使うものを、ここで1回だけ決める。

- `shared.json`: 準備したモデルの版（`prepared`。ファイルの形を変えたら1つ増やす）、番号で呼ぶものの名前（並び順がその番号）、大きさ、ハッシュの見本。
- `weights.json`: GGUFの重みの形式。GGUFの番号（`gguf`）、1ブロックの重みの数とバイト数、エキスパートに使うときにGPUの計算が読む形（`experts`。名前は `shared.json` の `weights`）。
- `families.json`: 対応するモデルの系統。名前はGGUFの `general.architecture`。`models/families/` のどの定義か（`definition`）、エキスパートに使える形（`experts`）、エキスパートがなくても動くか（`without_experts`）。モデルの系統を足すときは、ここに1行足す。
- `lines.txt`: CLIとエンジンの間を行き来する行の見本。`>` はエンジンへ、`<` はエンジンから。それぞれの意味は `engine/front/service.mojo` にある。

Pythonはこのファイルを読んで使う。`weights.json` と `families.json` は、Rustも読む。それ以外は、MojoとRustは自分のコードにも書き、検査（`pixi run check`）がここと比べる。
