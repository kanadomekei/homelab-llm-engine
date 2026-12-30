"""Checks that reading only what is new, in one conversation or in turns with another, gives the same answers as reading all of it again.

Usage: test_reuse PREPARED_FOLDER MODEL.gguf ANSWERS_LONG.json
"""

from std.sys import argv

from follow import *
from memory.places import common

comptime CHUNK = 512


def main() raises:
    var about = Prepared(String(argv()[1]), String(argv()[2]))
    about.chunk = CHUNK
    var e = Engine(about^, Settings(7200, keep=1 << 30))
    var texts = Texts(String(argv()[3]))
    var talk = texts.talk.copy()
    var talk_2 = texts.talk_2.copy()
    var question = texts.question.copy()
    var checks = Checks()
    var prompt = talk.prompt.copy()
    var answer = talk.answer.copy()
    var next_one = plus(plus(prompt, answer), question)
    _ = follow(e, Talk(List[Int](Span(prompt)[:600]), []), again=True)  # a warm-up

    var some = List[Int](Span(answer)[:48])

    def check(name: String, first: List[Talk], ids: List[Int], answer: List[Int], to_read: Int, exact: Bool = False, cuts: List[Int] = [], places: List[Int] = []) raises {mut e, mut checks}:
        var one = Talk(ids.copy(), answer.copy())
        e.about.chunk = 300
        var others = follow(e, one, again=True)
        e.about.chunk = CHUNK
        var whole = in_the_same_pieces(e, one, places) if len(places) else follow(e, one, again=True, cuts=cuts)
        e.past.forget()
        for t in first:
            _ = follow(e, t, again=False, keep=False)
        var ours = follow(e, one, again=False)
        checks.as_good(name, ours, whole, others, to_read, len(ids), exact)

    var tail = e.past.tail
    var short = List[Int](Span(answer)[:8])
    var more = List[Int](Span(answer)[:32])
    var start = plus(List[Int](Span(prompt)[: 2 * CHUNK]), List[Int](Span(question)[:tail]))
    check("the same chunks", [Talk(start^, [])], prompt, short, len(prompt) - 2 * CHUNK, exact=True)
    check("a new question", [talk.copy()], next_one, some, len(question))
    var changed = plus(plus(List[Int](Span(prompt)[:1500]), question), List[Int](Span(prompt)[1600:]))
    var points = CHUNK * e.past.sparse if e.past.vram.layers.fixed else 1  # linear attention can go on from a return point only
    check("changed in the middle", [talk.copy()], changed, more, len(prompt) - 1500 // points * points)
    var begin = common(prompt, talk_2.prompt)  # the template's own words
    if len(e.past.vram.layers.near) and len(talk_2.prompt) + len(talk_2.answer) > e.past.vram.layers.circle:
        begin = 0  # their windows are gone
    check("another conversation", [talk_2.copy()], prompt, more, len(prompt) - begin)
    check("the same prompt again", [talk.copy()], prompt, more, max(tail, 1))
    check("back to the first of two", [talk.copy(), talk_2.copy()], next_one, some, len(question))
    var third = Talk(next_one.copy(), answer.copy())
    check("back and forth", [talk.copy(), talk_2.copy(), third^, Talk(talk_2.prompt.copy(), [])], plus(plus(next_one, answer), question), short, len(question))
    # what a model thinks before its answer is left out of its next question
    var thought = List[Int]()
    while len(thought) < (e.past.vram.layers.circle + 100 if e.past.vram.layers.circle else 1000):  # so long that the windows before it are overwritten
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
    e.past.forget()
    var cuts = List[Int]()
    for i in range(3):
        var read = follow(e, ones[i], again=False, keep=False).read
        cuts = [(len(ones[i].prompt) - read) % CHUNK, known]
    if cuts[0] == 0:
        _ = cuts.pop(0)
    var places = List[Int]()
    if e.past.vram.layers.fixed:  # it also stops shortly before the end of what it is given
        cuts.clear()
        places = with_a_beginning(e, known, len(same) + len(other))
    check("a third one with the same beginning", ones, plus(same, other), more, len(same) + len(other) - known, exact=not e.past.vram.layers.fixed, cuts=cuts, places=places)
    print("     read in pieces up to", String(cuts if len(cuts) else places))
    # its next question drops the words that began the answer, and the window has moved on when the second conversation begins
    var one_turn = Talk(prompt.copy(), short.copy())
    var next_turn = Talk(plus(List[Int](Span(prompt)[: len(prompt) - 3]), question), short.copy())
    var another_turn = Talk(plus(List[Int](Span(prompt)[: len(prompt) - 3]), second), short.copy())
    var twice: List[Talk] = [one_turn.copy(), next_turn.copy(), small.copy(), one_turn.copy(), another_turn.copy(), small.copy()]
    check("the same question in a third one", twice, prompt, more, max(tail, 3))
    # two answers take turns: put away while it reads, and while it writes, one gives the same numbers as without
    e.past.forget()
    var whole = follow(e, Talk(prompt.copy(), more.copy()), again=True)
    e.past.forget()
    var r = Reading(e, prompt.copy())
    var put_away = 0
    while not r.next(e):
        if put_away == 0:  # after the first piece
            put_away += Int(e.past.pause())
            _ = follow(e, talk_2, again=False, keep=False)
            r.resume(e)
    var turns = Followed()
    turns.logits.append(List[Float32](e.runner.last_logits()))
    var lost = 0
    for i in range(len(more)):
        if i in [1, 9]:
            put_away += Int(e.past.pause())
            _ = follow(e, talk_2, again=False, keep=False)
            var all = plus(prompt, List[Int](Span(more)[: i + 1]))
            lost += len(all) - 1 - e.past.resume(all, asked=len(prompt))
        e.step(Span(more)[i : i + 1], len(prompt) + i)
        turns.logits.append(List[Float32](e.runner.last_logits()))
    var c = compare(turns, whole)
    checks.say(put_away == 3 and lost == 0 and (c[2] or c[1] < 0.1), String("two answers in turns, put away ", put_away, " times: ", lost, " tokens lost, off by ", Float64(Int(c[1] * 1e4)) / 1e4, " - the same bit for bit" if c[2] else ""))
    print(e.past.used() // 1_000_000, "MB of conversations in RAM")
    checks.end()
