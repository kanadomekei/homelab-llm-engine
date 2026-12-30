"""Reads conversations and compares what the model says next: for the checks that must give the same answers in two ways."""

from std.math import exp, log
from std.sys import exit

from base.json import *
from base.system import read_text, seconds
from runtime.engine import *
from runtime.reading import Reading
from text.picking import Logits, likeliest


comptime AT_ONCE = 64  # tokens of an answer that `follow` reads at once where nobody looks at the logits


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
        e.past.forget()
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
            out.logits.append(List[Float32](e.runner.last_logits()))

    note()
    var i = 0
    while i < len(t.answer):
        var n = 1 if keep else min(AT_ONCE, len(t.answer) - i)  # many at once are quicker, where nobody looks at the logits
        e.step(Span(t.answer)[i : i + n], len(t.prompt) + i)
        i += n
        note()
    return out^


def in_the_same_pieces(mut e: Engine, t: Talk, places: List[Int]) raises -> Followed:
    """Reads all of it, with a cut at each of these places."""
    e.past.forget()
    var out = Followed()
    var at = 0
    for place in places:
        while at < place:
            var end = min(at + e.about.chunk, place)
            e.step(Span(t.prompt)[at:end], at)
            at = end
    out.logits.append(List[Float32](e.runner.last_logits()))
    for i in range(len(t.answer)):
        e.step([t.answer[i]], at + i)
        out.logits.append(List[Float32](e.runner.last_logits()))
    return out^


def with_a_beginning(e: Engine, known: Int, length: Int) -> List[Int]:
    """Where a conversation of so many tokens is cut when another one has shown that the first `known` tokens are a common beginning. For
    models with a memory that cannot be cut short: which leave return points only there, and shortly before the end."""
    return [known - known % e.about.chunk, known, length - e.past.tail, length]


def after(e: Engine, t: Talk, length: Int) -> List[Int]:
    """The same for a conversation that goes on after this one, which `follow` read without keeping the logits."""
    var n = len(t.prompt)
    var out: List[Int] = [n - e.past.tail, n]
    for i in range(AT_ONCE, len(t.answer), AT_ONCE):
        out.append(n + i)
    out.extend([n + len(t.answer), length - e.past.tail, length])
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


struct Texts(Movable):
    """What the checks read: a long conversation, a shorter one, and a question to go on with."""

    var talk: Talk
    var talk_2: Talk
    var question: List[Int]

    def __init__(out self, path: String) raises:
        """`path`: ANSWERS_LONG.json"""
        self.talk = Talk([], [])
        self.talk_2 = Talk([], [])
        var rows = parse(read_text(path))
        for r in rows.items[]:
            if r["id"].text == "ja_notes_3000":
                self.talk = Talk(numbers_of(r["prompt"]), numbers_of(r["ids"]))
            elif r["id"].text == "code_900":
                self.talk_2 = Talk(numbers_of(r["prompt"]), numbers_of(r["ids"]))
        self.question = List[Int](Span(self.talk_2.prompt)[300:400])


struct Checks(Movable):
    var bad: Int

    def __init__(out self):
        self.bad = 0

    def say(mut self, ok: Bool, what: String):
        self.bad += Int(not ok)
        print("OK  " if ok else "FAIL", what, flush=True)

    def as_good(mut self, name: String, ours: Followed, whole: Followed, others: Followed, to_read: Int, of: Int, exact: Bool = False) raises:
        """`ours` came from memory, `whole` from reading everything, `others` from reading it in other pieces.

        Rounding differs a little with how a text is cut into pieces, with some texts more than with others. Going on from memory cannot
        be asked to do better than reading all of it in other pieces.
        """
        var c = compare(ours, whole)
        var usual = compare(others, whole)
        var n = Float64(len(ours.logits))
        var ok = ours.read == to_read and (c[2] if exact else (1 - c[0]) * n < max(1.5, 0.1 * n, 1.5 * (1 - usual[0]) * n) and c[1] < max(0.1, 2 * usual[1]))
        var how = "the same bit for bit" if c[2] else String("(in other pieces ", Float64(Int(usual[0] * 1000)) / 10, "%, ", Float64(Int(usual[1] * 1e4)) / 1e4, ")")
        self.say(
            ok,
            String(
                name, ": ", ours.read, " of ", of, " tokens read (to be read: ", to_read, "), ", Int(whole.seconds * 1e3), " -> ", Int(ours.seconds * 1e3),
                " ms; same top token ", Float64(Int(c[0] * 1000)) / 10, "%, off by ", Float64(Int(c[1] * 1e4)) / 1e4, " - ", how,
            ),
        )

    def end(self):
        print("OK" if self.bad == 0 else "FAIL")
        if self.bad:
            exit(1)
