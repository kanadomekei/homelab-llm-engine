# 3つの言語の約束事

Python（`models/`）、Mojo（`engine/`、`kernels/`）、Rust（`cli/`）が同じ意味で使うものを、ここで1回だけ決める。

- `shared.json`: 準備したモデルの版（`prepared`。ファイルの形を変えたら1つ増やす）、番号で呼ぶものの名前（並び順がその番号）、大きさ、ハッシュの見本。
- `lines.txt`: CLIとエンジンの間を行き来する行の見本。`>` はエンジンへ、`<` はエンジンから。それぞれの意味は `engine/front/service.mojo` にある。

Pythonはこのファイルを読んで使う。MojoとRustは自分のコードにも書き、検査（`pixi run check`）がここと比べる。
