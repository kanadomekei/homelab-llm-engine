"""Checks that trying several tokens at once changes nothing but the speed: whatever was wrong in a draft leaves no trace.

Usage: test_drafts PREPARED_FOLDER MODEL.gguf ANSWERS_LONG.json
"""

from std.sys import argv

from follow import *
from runtime.runner import TRIED
from front.answering import Answering
from front.drafts import repeated
from text.picking import Picker
from text.tokenizer import Tokenizer


def with_drafts(mut e: Engine, t: Talk, right: List[Int]) raises -> Followed:
    """Like `follow`, but in drafts of which the first `right[i]` tokens fit the answer, one after the other."""
    e.past.forget()
    var out = Followed()
    var r = Reading(e, t.prompt.copy())
    while not r.next(e):
        pass
    out.read = len(t.prompt)
    out.logits.append(List[Float32](e.runner.last_logits()))
    var i = 0
    var k = 0
    while i + TRIED <= len(t.answer):
        var n = right[k % len(right)]
        k += 1
        var draft = List[Int](Span(t.answer)[i : i + TRIED])
        for j in range(n, TRIED):
            draft[j] = 1000 + (i * 7919 + j) % 50000
        e.try_out(draft, len(t.prompt) + i, True)
        for j in range(n):
            out.logits.append(List[Float32](e.runner.logits_after(j)))
        if n < TRIED:
            e.take_back(draft, len(t.prompt) + i, n, go_on=True)
        i += n
    return out^


def first(f: Followed, n: Int) -> Followed:
    var out = Followed()
    for i in range(n):
        out.logits.append(f.logits[i].copy())
    return out^


def describe(numbers: List[Int]) -> String:
    var out = String()
    for n in numbers:
        out += ("" if not out else ", ") + String(n)
    return out^


def main() raises:
    var checks = Checks()
    checks.say(repeated([1, 2, 3, 4, 5, 6, 7, 1, 2], [3]) == [3, 4, 5, 6], "what followed the same three tokens")
    checks.say(repeated([1, 2, 3, 4, 5, 6, 1, 2, 3, 9, 8, 7, 1], [2, 3]) == [3, 9, 8, 7], "the most recent time")
    checks.say(len(repeated([1, 2, 3, 4, 5, 1, 2, 4], [])) == 0 and len(repeated([], [5])) == 0, "nothing without them")

    var about = Prepared(String(argv()[1]), String(argv()[2]))
    var tok = Tokenizer(about.folder)
    var e = Engine(about^, Settings(7200, keep=1 << 30))
    e.warm_up()
    var texts = Texts(String(argv()[3]))
    var one = Talk(texts.talk_2.prompt.copy(), List[Int](Span(texts.talk_2.answer)[:64]))
    var usual = follow(e, one, again=True)
    # four at once are calculated a little differently from one at a time, so drafts that are all right show what is usual
    var whole = with_drafts(e, one, [TRIED])
    var c = compare(whole, first(usual, len(whole.logits)))
    # and the measure is how much it matters to read the question in other pieces: more with some models than with others
    var chunk = e.about.chunk
    e.about.chunk = 300
    var others = first(follow(e, one, again=True), len(whole.logits))
    e.about.chunk = chunk
    var other = compare(others, first(usual, len(whole.logits)))
    checks.say(
        c[0] > min(0.9, other[0] - 0.05) and c[1] < max(0.2, other[1]),
        String("four at once and one at a time: same top token ", Int(c[0] * 100), "%, off by ", c[1], " (in other pieces ", Int(other[0] * 100), "%, ", other[1], ")"),
    )
    var ways: List[List[Int]] = [[1], [2], [3], [1, 4, 2, 3]]
    for right in ways:
        var ours = with_drafts(e, one, right)
        var n = min(len(ours.logits), len(whole.logits))
        ours.logits.shrink(n)
        checks.as_good(String("drafts of which ", describe(right), " tokens are right"), ours, first(whole, n), first(usual, n), len(one.prompt), len(one.prompt))

    # how much time they save, or cost
    def write(name: String, prompt: String, chance: Float64) raises {mut e, imm tok}:
        var times = List[Float64]()
        var said = List[String]()
        for on in [False, True, False]:  # the first time only brings the experts it needs to VRAM
            e.past.forget()
            e.drafts = on
            var a = Answering(e, tok, tok.encode(prompt), 300, Picker(chance, start=1))
            while not a.finished:
                _ = a.next(e, tok)
            times.append(a.token_ms())
            said.append(tok.decode_all(a.written))
        e.drafts = True
        print(t"     {tenths(times[2])} -> {tenths(times[1])} ms a token at temperature {chance},", "the same text" if said[2] == said[1] else "another text", "for", name)

    var prompts = parse(read_text(String(argv()[4])))  # from cli/src/bin/skiff-checks.rs
    write("changing a program", prompts[0].text, 0)
    write("changing a program", prompts[0].text, 0.7)
    write("a text about the seasons", prompts[1].text, 0)
    write("a story", prompts[2].text, 0)
    checks.end()
