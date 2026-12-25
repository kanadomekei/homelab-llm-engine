"""Checks that reading only what is new, in one conversation or in turns with another, gives the same answers as reading all of it again.

Usage: test_reuse PREPARED_FOLDER MODEL.gguf REFERENCE_LONG.json SLOTS. The same cases as in tests/reuse.py.
"""

from std.math import exp, log
from std.sys import argv, exit

from conversations import TAIL, common
from engine import *
from json import *
from picking import Logits, likeliest
from system import read_text

comptime CHUNK = 512


def ids_of(v: Value) -> List[Int]:
    var out = List[Int]()
    for i in range(len(v)):
        out.append(v[i].number)
    return out^


def plus(a: List[Int], b: List[Int]) -> List[Int]:
    var out = a.copy()
    out.extend(Span(b))
    return out^


struct Talk(Copyable, Movable):
    var prompt: List[Int]
    var answer: List[Int]

    def __init__(out self, var prompt: List[Int], var answer: List[Int]):
        self.prompt = prompt^
        self.answer = answer^


struct Followed(Movable):
    """The logits after a prompt and after every token of a given answer."""

    var logits: List[List[Float32]]
    var read: Int
    var seconds: Float64

    def __init__(out self):
        self.logits = List[List[Float32]]()
        self.read = 0
        self.seconds = 0


def follow(mut e: Engine, t: Talk, again: Bool, keep: Bool = True, cuts: List[Int] = []) raises -> Followed:
    """`cuts`: reads up to each of these first, then the rest."""
    if again:
        e.forget()
    for cut in cuts:
        var begin = Reading(e, List[Int](Span(t.prompt)[:cut]))
        while not begin.next(e):
            pass
    var out = Followed()
    var r = Reading(e, t.prompt.copy())
    var start = seconds()
    while not r.next(e):
        pass
    out.seconds = seconds() - start
    out.read = len(t.prompt) - r.reused

    def note() raises {mut out, imm e, imm keep}:
        if keep:
            out.logits.append(List[Float32](Span[Float32, MutUntrackedOrigin](unsafe_ptr=Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(e.logits.unsafe_ptr())), length=e.about.vocab)))

    note()
    var i = 0
    while i < len(t.answer):
        var n = 1 if keep else min(64, len(t.answer) - i)  # many at once are quicker, where nobody looks at the logits
        e.step(Span(t.answer)[i : i + n], len(t.prompt) + i)
        i += n
        note()
    return out^


def compare(a: Followed, b: Followed) -> Tuple[Float64, Float64, Bool]:
    """How often the likeliest token is the same, how far the 20 likeliest ones' log-probabilities are apart, and whether all is equal."""

    def shares(x: List[Float32], tokens: List[Int]) -> List[Float64]:
        var best = 0.0
        for v in x:
            best = max(best, Float64(v))
        var sum = 0.0
        for v in x:
            sum += exp(Float64(v) - best)
        var out = List[Float64]()
        for t in tokens:
            out.append(Float64(x[t]) - best - log(sum))
        return out^

    var same = 0
    var off = 0.0
    var equal = True
    for i in range(len(a.logits)):
        var there = Logits(unsafe_ptr=Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(b.logits[i].unsafe_ptr())), length=len(b.logits[i]))
        var here = Logits(unsafe_ptr=Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(a.logits[i].unsafe_ptr())), length=len(a.logits[i]))
        var top = likeliest(there, 20)
        same += Int(likeliest(here, 1)[0] == top[0])
        var x = shares(a.logits[i], top)
        var y = shares(b.logits[i], top)
        for k in range(20):
            off += abs(x[k] - y[k]) / 20
        equal = equal and a.logits[i] == b.logits[i]
    var n = Float64(len(a.logits))
    return (Float64(same) / n, off / n, equal)


def main() raises:
    var about = Model(String(argv()[1]), String(argv()[2]))
    about.chunk = CHUNK
    var e = Engine(about^, 7200, keep=1 << 30, slots=atol(argv()[4]))
    var rows = parse(read_text(String(argv()[3])))
    var talk = Talk([], [])
    var talk_2 = Talk([], [])
    for r in rows.items[]:
        if r["id"].text == "ja_notes_3000":
            talk = Talk(ids_of(r["prompt"]), ids_of(r["ids"]))
        elif r["id"].text == "code_900":
            talk_2 = Talk(ids_of(r["prompt"]), ids_of(r["ids"]))
    var bad = 0
    var question = List[Int](Span(talk_2.prompt)[300:400])
    var prompt = talk.prompt.copy()
    var answer = talk.answer.copy()
    var next_one = plus(plus(prompt, answer), question)
    _ = follow(e, Talk(List[Int](Span(prompt)[:600]), []), again=True)  # a warm-up

    # Rounding differs a little with how a text is cut into pieces. Going on from memory cannot be asked to do better than that.
    var some = List[Int](Span(answer)[:48])
    var whole = follow(e, Talk(next_one.copy(), some.copy()), again=True)
    e.about.chunk = 300
    var usual = compare(follow(e, Talk(next_one.copy(), some.copy()), again=True), whole)
    e.about.chunk = CHUNK
    print(t"to compare with, all read again but 300 at once: same top token {usual[0]}, log-probabilities off by {usual[1]}")

    def check(name: String, first: List[Talk], ids: List[Int], answer: List[Int], to_read: Int, exact: Bool = False, cuts: List[Int] = []) raises {mut e, mut bad, imm usual}:
        var one = Talk(ids.copy(), answer.copy())
        var whole = follow(e, one, again=True, cuts=cuts)
        e.forget()
        for t in first:
            _ = follow(e, t, again=False, keep=False)
        var ours = follow(e, one, again=False)
        var c = compare(ours, whole)
        var ok = ours.read == to_read and (c[2] if exact else c[0] > 0.9 and c[1] < max(0.1, 2 * usual[1]))
        bad += Int(not ok)
        print(
            "OK  " if ok else "FAIL", name + ":", ours.read, "of", len(ids), "tokens read (to be read:", String(to_read) + "),", Int(whole.seconds * 1e3), "->",
            Int(ours.seconds * 1e3), "ms; same top token", Float64(Int(c[0] * 1000)) / 10, "%, off by", Float64(Int(c[1] * 1e4)) / 1e4, "- the same bit for bit" if c[2] else "", flush=True,
        )

    var tail = e.past.tail
    var short = List[Int](Span(answer)[:8])
    var more = List[Int](Span(answer)[:32])
    var start = plus(List[Int](Span(prompt)[: 2 * CHUNK]), List[Int](Span(question)[:tail]))
    check("the same chunks", [Talk(start^, [])], prompt, short, len(prompt) - 2 * CHUNK, exact=True)
    check("a new question", [talk.copy()], next_one, some, len(question))
    var changed = plus(plus(List[Int](Span(prompt)[:1500]), question), List[Int](Span(prompt)[1600:]))
    var points = CHUNK * e.past.sparse if e.past.fixed else 1  # linear attention can go on from a return point only
    check("changed in the middle", [talk.copy()], changed, more, len(prompt) - 1500 // points * points)
    var begin = common(prompt, talk_2.prompt)  # the template's own words
    if len(e.past.near) and len(talk_2.prompt) + len(talk_2.answer) > e.past.circle:
        begin = 0  # their windows are gone
    check("another conversation", [talk_2.copy()], prompt, more, len(prompt) - begin)
    check("the same prompt again", [talk.copy()], prompt, more, max(tail, 1))
    check("back to the first of two", [talk.copy(), talk_2.copy()], next_one, some, len(question))
    var third = Talk(next_one.copy(), answer.copy())
    check("back and forth", [talk.copy(), talk_2.copy(), third^, Talk(talk_2.prompt.copy(), [])], plus(plus(next_one, answer), question), short, len(question))
    # what a model thinks before its answer is left out of its next question
    var thought = List[Int]()
    while len(thought) < (e.past.circle + 100 if e.past.circle else 1000):  # so long that the windows before it are overwritten
        thought.append(answer[len(thought) % len(answer)])
    var left = len(question) + tail
    check("after a long thought", [Talk(prompt.copy(), thought.copy())], plus(prompt, question), more, left)
    check("that, in two conversations", [Talk(prompt.copy(), thought.copy()), talk_2.copy()], plus(prompt, question), more, left)
    var other_end = plus(List[Int](Span(prompt)[: len(prompt) - 4]), question)
    check("its question ends differently", [Talk(prompt.copy(), thought.copy()), talk_2.copy()], other_end, more, len(question))
    # a program begins every conversation with the same instructions; the second time shows where they end, the third need not read them
    var same = List[Int](Span(prompt)[:2400])
    var small = Talk(List[Int](Span(talk_2.prompt)[:300]), [])
    var second = List[Int](Span(talk_2.prompt)[400:500])
    var other = List[Int](Span(prompt)[2600:2700])
    var ones: List[Talk] = [Talk(plus(same, question), thought.copy()), small.copy(), Talk(plus(same, second), thought.copy()), small.copy()]
    var known = common(plus(same, question), plus(same, second))
    # to be the same bit for bit, all of it must be read in the same pieces: the second one's begin where it left the others
    e.forget()
    var cuts = List[Int]()
    for i in range(3):
        var read = follow(e, ones[i], again=False, keep=False).read
        cuts = [(len(ones[i].prompt) - read) % CHUNK, known]
    if cuts[0] == 0:
        _ = cuts.pop(0)
    if e.past.fixed:  # it also stops shortly before the end of what it is given
        cuts.clear()
    check("a third one with the same beginning", ones, plus(same, other), more, len(same) + len(other) - known, exact=not e.past.fixed, cuts=cuts)
    print("     read in pieces up to", String(cuts))
    # its next question drops the words that began the answer, and the window has moved on when the second conversation begins
    var one_turn = Talk(prompt.copy(), short.copy())
    var next_turn = Talk(plus(List[Int](Span(prompt)[: len(prompt) - 3]), question), short.copy())
    var another_turn = Talk(plus(List[Int](Span(prompt)[: len(prompt) - 3]), second), short.copy())
    var twice: List[Talk] = [one_turn.copy(), next_turn.copy(), small.copy(), one_turn.copy(), another_turn.copy(), small.copy()]
    check("the same question in a third one", twice, prompt, more, max(tail, 3))
    print(e.past.used() // 1_000_000, "MB of conversations in RAM")
    print("OK" if bad == 0 else "FAIL")
    if bad:
        exit(1)
