"""Longer comparison of chat models, through the running chat server, so the settings are the ones used every day.

  questions.py pick                         choose the questions (in the scoring container)
  questions.py ask MODEL [HALF]             answer them; answers already saved are skipped, so it can be stopped and restarted
  questions.py score MODEL...               grade every saved answer (in the scoring container, without network)
  questions.py speed MODEL [RUNS]           first-token time and speed at three prompt lengths

Questions: JamC-QA 50 (Japanese knowledge), PolyMath-ja 40 (maths, only those whose answer is one number), LiveCodeBench test6 40 (coding,
January to April 2025), M-IFEval-ja 50 (following instructions), and 8 of our own to compare the writing by eye. They stay outside this repository.
"""

import base64
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DIR = Path(os.environ.get("BENCH_DIR", Path.home() / ".cache/homelab-bench"))
URL = "http://127.0.0.1:8080"
LIMIT = dict.fromkeys(
    ("jamc", "poly", "lcb", "mif", "own"), 16000
)  # thinking included; half of the 32k context
COUNT = {"jamc": 50, "poly": 40, "lcb": 40, "mif": 50, "own": 8}
OWN = [
    "友人が転職するか迷っています。相談に乗るつもりで、300字程度で声をかけてください。",
    "取引先への納期遅れをお詫びするメールを書いてください。遅れは3日、原因は部品の入荷遅れです。",
    "「雨の日の図書館」という題で、400字程度の短い物語を書いてください。",
    "電子レンジで食べ物が温まる仕組みを、中学生にも分かるように説明してください。",
    "賃貸と持ち家のどちらがよいか、両方の考え方を公平に整理してください。",
    "次の文を、意味を変えずに自然な日本語に直してください。「本件に関しましては、弊社としましては検討を行わせていただいた結果、実施をしないという形にさせていただくことになりました。」",
    "Translate into natural Japanese: \"I didn't mean to be blunt, but we've been going in circles, and somebody had to say it.\"",
    "初めて一人暮らしをする人へ、最初の1か月で気をつけることを教えてください。",
]


# ---- grading helpers


def number(s):
    """The value of a short LaTeX answer that is a single number, or None."""
    s = str(s).strip().strip("$").strip().rstrip(".。")
    s = re.sub(
        r"\\(?:text|mathrm|textbf|mathbf)\s*\{[^{}]*\}|\\[,;!: ]|\\left|\\right|\\\$|\^\\circ|\^\{\\circ\}|\\%|%|[円個人通り度]",
        "",
        s,
    )
    s = s.replace("{,}", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("−", "-")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    if "=" in s:
        s = s.rsplit("=", 1)[1]
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"((\1)/(\2))", s)
    for _ in range(6):
        s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\s*\[([^\[\]]*)\]\s*\{([^{}]*)\}", r"((\2)**(1/(\1)))", s)
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"((\1)**0.5)", s)
        s = re.sub(r"\\sqrt\s*(\d)", r"((\1)**0.5)", s)
        s = re.sub(r"\^\s*\{([^{}]*)\}", r"**(\1)", s)
    s = (
        s.replace("^", "**")
        .replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("\\pi", "(pi)")
        .replace("π", "(pi)")
    )
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"(?<=[\d)])(?=\()", "*", s)
    s = re.sub(r"(?<=\))(?=\d)", "*", s)
    if (
        not s
        or len(s) > 80
        or not re.fullmatch(r"(?:\d|\.|[-+*/()]|pi)+", s)
        or re.search(r"\*\*\(?\d{4,}|\*\*\(?\d+\)?\*\*", s)
    ):
        return None
    try:
        v = eval(s, {"__builtins__": {}}, {"pi": math.pi})
    except Exception:
        return None
    return v if isinstance(v, (int, float)) else None


def boxed(text):
    """The contents of the last \\boxed{...}."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    depth, start = 1, i + 7
    for j in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if not depth:
            return text[start:j]


def same(a, b):
    a, b = number(a), number(b)
    if a is None or b is None:
        return False
    return a == b if isinstance(a, int) and isinstance(b, int) else math.isclose(a, b, rel_tol=1e-6)


def code_ok(q, text, timeout=10):
    """Runs the last Python block on every test. Meant for the scoring container only."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    if not blocks:
        return False, "no code"
    code, d = blocks[-1], Path("/tmp") / re.sub(r"\W", "_", q["id"])
    d.mkdir(exist_ok=True)
    head = "import sys; sys.setrecursionlimit(50000); sys.set_int_max_str_digits(0)\nfrom typing import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom itertools import *\nfrom functools import *\nfrom math import *\nimport math, collections, heapq, bisect, itertools, functools, string, re, random, operator\n"
    tail = (
        f"\nimport json as _j\nprint('\\n@@'+_j.dumps(Solution().{q['fn']}(*[_j.loads(x) for x in sys.stdin.read().split('\\n')])))\n"
        if q["fn"]
        else ""
    )
    (d / "a.py").write_text(head + code + tail)
    for n, t in enumerate(q["tests"], 1):
        try:
            r = subprocess.run(
                [sys.executable, str(d / "a.py")],
                input=t["input"],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"too slow on test {n}/{len(q['tests'])}"
        if r.returncode:
            return False, f"error on test {n}/{len(q['tests'])}: {r.stderr.strip()[-120:]}"
        if q["id"] == "abc397_d":
            good = cubes_ok(int(t["input"]), r.stdout, t["output"])
        elif q["fn"]:
            good = json.loads(r.stdout.rsplit("@@", 1)[1]) == json.loads(t["output"])
        else:
            a, b = r.stdout.split(), t["output"].split()
            good = a == b or (len(a) == len(b) and all(x == y or near(x, y) for x, y in zip(a, b)))
        if not good:
            return False, f"wrong on test {n}/{len(q['tests'])}"
    return True, f"{len(q['tests'])} tests"


def cubes_ok(n, got, expected):
    """abc397_d accepts any x^3 - y^3 = n with x, y >= 1, but one saved answer is "3 0" for n = 27, where the right output is -1."""
    try:
        v, e = [int(x) for x in got.split()], [int(x) for x in expected.split()]
    except ValueError:
        return False
    return v == [-1] if e == [-1] or 0 in e else len(v) == 2 and min(v) > 0 and v[0] ** 3 - v[1] ** 3 == n


def near(x, y):
    """Only for decimals: whole numbers must match exactly."""
    try:
        return "." in y and math.isclose(float(x), float(y), rel_tol=1e-6, abs_tol=1e-6)
    except ValueError:
        return False


# ---- in the scoring container


def pick():
    import io
    import pickle
    import zlib

    import pyarrow.parquet as pq

    class TextOnly(pickle.Unpickler):  # the hidden tests are a pickled string; refuse anything else
        def find_class(self, *a):
            raise ValueError("unexpected object in the test data")

    rng, out, data = random.Random(1), [], DIR / "data"
    for r in rng.sample(pq.read_table(data / "jamc/test.parquet").to_pylist(), COUNT["jamc"]):
        choices = [r[f"choice{i}"] for i in range(4)]
        out.append(
            {
                "set": "jamc",
                "id": r["qid"],
                "level": r["category"],
                "answer": r["answer_index"] + 1,
                "prompt": "次の問題に、選択肢から1つ選んで答えてください。最後の行に「答え: 番号」の形で書いてください。\n\n"
                + r["question"]
                + "\n"
                + "\n".join(f"{i}. {c}" for i, c in enumerate(choices, 1)),
            }
        )
    for level in ("low", "medium", "high", "top"):
        rows = [
            r
            for r in pq.read_table(data / f"poly/{level}.parquet").to_pylist()
            if number(r["answer"]) is not None
        ]
        print(f"PolyMath {level}: {len(rows)} of 125 have one number as the answer")
        for r in rng.sample(rows, COUNT["poly"] // 4):
            out.append(
                {
                    "set": "poly",
                    "id": f"{level}-{r['id']}",
                    "level": level,
                    "answer": r["answer"],
                    "prompt": r["question"]
                    + "\n\n最終的な答えは1つの数値にして、\\boxed{} の中に入れてください。",
                }
            )
    rows = [json.loads(l) for l in open(data / "lcb/test6.jsonl")]
    for level, n in (("easy", 14), ("medium", 13), ("hard", 13)):
        for r in rng.sample([r for r in rows if r["difficulty"] == level], n):
            hidden = json.loads(
                TextOnly(io.BytesIO(zlib.decompress(base64.b64decode(r["private_test_cases"])))).load()
            )
            tests, fn = (
                json.loads(r["public_test_cases"]) + hidden,
                json.loads(r["metadata"]).get("func_name"),
            )
            how = (
                f"Use this starter code:\n```python\n{r['starter_code']}\n```"
                if r["starter_code"]
                else "The program must read the input from stdin and write the answer to stdout."
            )
            out.append(
                {
                    "set": "lcb",
                    "id": r["question_id"],
                    "level": level,
                    "fn": fn,
                    "tests": [{k: t[k] for k in ("input", "output")} for t in tests],
                    "prompt": f"Solve this problem in Python so that it passes all tests.\n\n{r['question_content']}\n\n{how} Give the complete solution in one ```python code block.",
                }
            )
    for r in rng.sample(
        [json.loads(l) for l in open(data / "mif/M-IFEval-main/data/ja_input_data.jsonl")], COUNT["mif"]
    ):
        out.append(
            {
                "set": "mif",
                "id": str(r["key"]),
                "level": "+".join(x.split(":")[1] for x in r["instruction_id_list"]),
                "rules": r["instruction_id_list"],
                "kwargs": r["kwargs"],
                "prompt": r["prompt"],
            }
        )
    out += [{"set": "own", "id": str(i), "level": "", "prompt": p} for i, p in enumerate(OWN, 1)]
    seen = {}
    for q in out:
        q["half"] = seen[q["set"]] = 3 - seen.get(q["set"], 2)  # 1, 2, 1, 2 ... inside every set
    (DIR / "out/questions.json").write_text(json.dumps(out, ensure_ascii=False))
    print({s: sum(q["set"] == s for q in out) for s in COUNT})


def grade(q, r):
    text = r["answer"]
    if q["set"] == "jamc":
        m = re.findall(r"答え\s*[*]*\s*[::]\s*[*「\s]*([1-4])", text)
        return bool(m) and int(m[-1]) == q["answer"], m[-1] if m else "no answer"
    if q["set"] == "poly":
        b = boxed(text)
        return b is not None and same(b, q["answer"]), f"{b} / {q['answer']}"
    if q["set"] == "lcb":
        return code_ok(q, text)
    if q["set"] == "mif":
        from unittest.mock import MagicMock

        for lang in ("en", "es", "fr"):
            sys.modules.setdefault(
                f"instructions.{lang}_instructions", MagicMock()
            )  # only the Japanese rules are used
        import instructions_registry as reg
        import langdetect

        langdetect.DetectorFactory.seed = 0
        got, official = [], []
        for name, kw in zip(q["rules"], q["kwargs"]):
            rule = reg.INSTRUCTION_DICT[name](name)
            rule.build_description(**kw)
            args = rule.get_instruction_args()
            if args and "prompt" in args:
                rule.build_description(prompt=q["prompt"])
            good = bool(text.strip() and rule.check_following(text))
            official.append(good)
            # The official check looks for the keyword among single words, so one that splits in two (創造性 = 創造 + 性) can never be found.
            if name == "ja:keywords:existence":
                good = all(w in text for w in kw["keywords"])
            if name == "ja:keywords:frequency":
                good = bool(text.strip()) and (
                    text.count(kw["keyword"]) >= kw["frequency"]
                    if kw["relation"] == "以上"
                    else text.count(kw["keyword"]) < kw["frequency"]
                )
            got.append(good)
        return all(got), f"official={'ok' if all(official) else 'NG'} " + " ".join(
            f"{n[3:]}={'ok' if g else 'NG'}" for n, g in zip(q["rules"], got)
        )
    return None, ""


def grade_all(models):
    qs = {(q["set"], q["id"]): q for q in json.loads((DIR / "out/questions.json").read_text())}
    for m in models:
        rows = [json.loads(l) for l in open(DIR / f"out/{m}.jsonl")]

        def one(r):
            try:
                ok, note = grade(qs[r["set"], r["id"]], r)
            except Exception as e:
                ok, note = False, f"grader: {type(e).__name__}: {e}"
            return {k: r[k] for k in ("set", "id", "end", "tokens", "seconds", "tps")} | {
                "level": qs[r["set"], r["id"]]["level"],
                "ok": ok,
                "note": note,
            }

        with ThreadPoolExecutor(2) as pool:
            done = list(pool.map(one, rows))
        (DIR / f"out/{m}.score.json").write_text(json.dumps(done, ensure_ascii=False, indent=0))


# ---- on the host


def container(*args):
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory",
            "3g",
            "--cpus",
            "2",
            "--pids-limit",
            "200",
            "--cap-drop",
            "ALL",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--read-only",
            "--tmpfs",
            "/tmp:size=200m",
            "-v",
            f"{DIR}/data:/b/data:ro",
            "-v",
            f"{DIR}/out:/b/out",
            "-v",
            f"{Path(__file__).resolve()}:/x/bench.py:ro",
            "-e",
            "BENCH_DIR=/b",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONPATH=/b/data/mif/M-IFEval-main",
            "bench-score",
            "python3",
            "/x/bench.py",
            *args,
        ],
        check=True,
    )


def key():
    return subprocess.check_output(
        [os.environ.get("LLAMA_CONTAINER", "docker"), "exec", "llama-swap", "printenv", "INFERENCE_API_KEY"],
        text=True,
    ).strip()


def ask(model, text, limit, token, seed=1):
    """Streams one answer. The server's own temperature and top-p apply. Stops when the model only repeats itself."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": limit,
        "seed": seed,
        "cache_prompt": False,
        "stream": True,
        "timings_per_token": True,
    }
    q = urllib.request.Request(
        URL + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    got, end, tm, start, first = {"reasoning_content": "", "content": ""}, "no end", {}, time.time(), None
    with urllib.request.urlopen(q, timeout=600) as f:
        for n, line in enumerate(f):
            if not line.startswith(b"data: {"):
                continue
            r = json.loads(line[6:])
            tm = r.get("timings") or tm
            for c in r.get("choices", []):
                end = c.get("finish_reason") or end
                for k in got:
                    if c["delta"].get(k):
                        got[k] += c["delta"][k]
                        first = first or time.time() - start
            tail = (got["reasoning_content"] + got["content"])[-1000:]
            if n % 100 == 0 and len(tail) == 1000 and tail.count(tail[-25:]) >= 10:
                end = "repeats"
                break
    if not tm:
        raise RuntimeError("no answer from the server")
    return {
        "end": end,
        "tokens": tm["predicted_n"],
        "seconds": round(time.time() - start, 1),
        "tps": round(tm["predicted_per_second"], 1),
        "first": round(first or 0, 2),
        "prompt_n": tm["prompt_n"],
        "prompt_tps": round(tm["prompt_per_second"], 1),
        "thinking": got["reasoning_content"],
        "answer": got["content"],
    }


def ask_all(model, half, only=None):
    qs, token, path = json.loads((DIR / "out/questions.json").read_text()), key(), DIR / f"out/{model}.jsonl"
    done = {(r["set"], r["id"]) for r in map(json.loads, open(path))} if path.exists() else set()
    todo = [q for q in qs if (q["set"], q["id"]) not in done and half in (0, q["half"])][:only]
    ask(
        model, "はい、とだけ答えてください。", 50, token
    )  # loads the model, so its loading time is not counted below
    t = time.time()
    with open(path, "a") as f:
        for i, q in enumerate(todo, 1):
            for attempt in (1, 2):
                try:
                    r = ask(model, q["prompt"], LIMIT[q["set"]], token)
                    break
                except (OSError, RuntimeError) as e:
                    if attempt == 2:
                        raise
                    print(f"  retry {q['set']} {q['id']}: {e}", flush=True)
                    time.sleep(20)
            f.write(json.dumps({"set": q["set"], "id": q["id"], **r}, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"{model[:8]} {i:3d}/{len(todo)} {q['set']:4s} {q['level'][:14]:14s} {r['tokens']:6d} tok {r['tps']:5.1f}/s {r['end']:7s} total {(time.time() - t) / 60:5.1f} min",
                flush=True,
            )


def speed(model, runs):
    token = key()
    ask(model, "はい、とだけ答えてください。", 50, token)
    text = "".join(p.read_text() for p in sorted((Path(__file__).resolve().parents[2] / "docs").glob("*.md")))
    size = lambda n: ask(model, text[:n] + "\n\n一言で。", 1, token)["prompt_n"]
    per = size(20000) / len(text[:20000])
    assert len(text) * per > 28000 or print("the notes are too short; repeating them") or True
    text *= 1 + int(30000 / per / len(text))
    rows = []
    for run in range(runs):
        for want in (0, 8000, 28000):
            body = (
                f"[{run}-{random.random()}]\n"
                + text[: int(want / per)]
                + "\n\n"
                + (
                    "上の文書の要点を、日本語で詳しくまとめてください。"
                    if want
                    else "日本の四季について、詳しく説明してください。"
                )
            )
            r = ask(model, body, 400, token, seed=run)
            rows.append(
                {"want": want, **{k: r[k] for k in ("first", "prompt_n", "prompt_tps", "tps", "tokens")}}
            )
            print(rows[-1], flush=True)
    (DIR / f"out/{model}.speed.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    (DIR / "out").mkdir(parents=True, exist_ok=True)
    inside = os.environ.get("BENCH_DIR") == "/b"
    if cmd == "pick":
        pick() if inside else container("pick")
    elif cmd == "score":
        grade_all(args) if inside else container("score", *args)
    elif cmd == "ask":
        ask_all(args[0], int(args[1]) if len(args) > 1 else 0, int(args[2]) if len(args) > 2 else None)
    elif cmd == "speed":
        speed(args[0], int(args[1]) if len(args) > 1 else 3)
