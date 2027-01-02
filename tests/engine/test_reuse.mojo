"""Checks that reading only what is new, in one conversation or in turns with another, gives the same answers as reading all of it again.

Usage: test_reuse PREPARED_FOLDER MODEL.gguf ANSWERS_LONG.json
"""

from std.sys import argv

from follow import *
from plan.budget import reads_between_points
from plan.places import common

comptime CHUNK = 512

comptime LENGTH = 7200


def in_name_only(mut r: Reading, mut e: Engine) raises -> Bool:
    """As `Reading.next`, but nothing is calculated: only what is saved, forgotten and brought back is real. That is quick."""
    var n = len(r.ids)
    var end = e.past.piece(r.at, r.begun, n, e.about.chunk, r.pieces)
    e.past.overwrite(r.at, end)
    e.past.written(Span(r.ids)[r.at : end], r.at)
    r.at = end
    r.pieces += 1
    e.past.piece_read(end, r.begun, n)
    return end == n


def in_turns(mut e: Engine, before: List[Int], both: List[List[Int]], limit: Int, pieces: Int) raises -> Tuple[Bool, Int, Int]:
    """Two conversations come together after another one, and are read so many pieces a turn, as front/service.mojo does with seconds. `limit`:
    bytes of RAM for conversations. Whether both came to their end, how many tokens a turn had read in vain, and how often they changed."""
    e.past.forget()
    var usual = (e.past.ram.limit, e.past.sparse)
    e.past.ram.limit = limit
    e.past.sparse = reads_between_points(e.past.vram.layers.shapes, limit)
    var first = Reading(e, before.copy())
    while not in_name_only(first, e):
        pass
    var open: List[Reading] = [Reading(e, both[0].copy())]
    var begun = 1
    var lost = 0
    var changes = 0
    var read = 0
    var alone = False
    while len(open) and read < 20 * LENGTH // CHUNK:  # far more pieces than all have, even if each is read twice
        var over = False
        for _ in range(pieces):
            read += 1
            over = in_name_only(open[0], e)
            if over:
                break
        if over:
            _ = open.pop(0)
        elif alone or (len(open) == 1 and begun == 2):
            continue
        elif not e.past.pause(len(both[1]) if begun == 1 else 0):
            alone = True
            continue
        else:
            changes += 1
            var last = open.pop(0)
            open.append(last^)
        alone = False
        if begun == 1:
            open.insert(0, Reading(e, both[1].copy()))
            begun = 2
        elif len(open):
            var at = open[0].at
            open[0].resume(e)
            lost += max(at - open[0].at, 0)
    var ended = len(open) == 0
    e.past.forget()
    e.past.ram.limit = usual[0]
    e.past.sparse = usual[1]
    return (ended, lost, changes)


def after_many_turns(mut e: Engine, limit: Int, turns: Int) raises -> Tuple[Bool, Int, Int, Int]:
    """A conversation goes on for so many turns, each of which leaves return points. While it writes its last answer a short question comes,
    three times. Whether there was RAM for both each time, how many tokens the conversation read again, how many its next question had to
    read beside what was new, and how many return points were left."""
    e.past.forget()
    var usual = (e.past.ram.limit, e.past.sparse)
    e.past.ram.limit = limit
    e.past.sparse = reads_between_points(e.past.vram.layers.shapes, limit)

    def write(mut e: Engine, mut all: List[Int], n: Int) raises:
        """As in front/answering.mojo: a token is read when the next one is wanted, so the last one has not been."""
        for _ in range(n):
            var at = len(e.past.held())
            e.past.overwrite(at, len(all))
            e.past.written(Span(all)[at:], at)
            all.append((len(all) * 13) % 1000)

    var ids = List[Int]()
    var all = List[Int]()
    for turn in range(turns):
        for i in range(150):
            ids.append((i * 7 + turn) % 1000)
        var r = Reading(e, ids.copy())
        while not in_name_only(r, e):
            pass
        all = ids.copy()
        all.append(1)
        write(e, all, 20)
    var both = True
    var again = 0
    for t in range(3):
        var short = List[Int](length=60, fill=t + 1)
        if not e.past.pause(len(short)):
            both = False
            break
        var r = Reading(e, short^)
        while not in_name_only(r, e):
            pass
        again += len(all) - 1 - e.past.resume(all, asked=len(ids))
        write(e, all, 20)
    var points = len(e.past.vram.now.points)
    var asked = len(ids)
    for i in range(150):  # what it has written looks different now
        ids.append((i * 7 + turns) % 1000)
    var beside = asked - e.past.recall(ids)
    e.past.forget()
    e.past.ram.limit = usual[0]
    e.past.sparse = usual[1]
    return (both, again, beside, points)


def main() raises:
    var about = Prepared(String(argv()[1]), String(argv()[2]))
    about.chunk = CHUNK
    var e = Engine(about^, Settings(LENGTH, keep=1 << 30))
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
    var points = CHUNK * e.past.sparse if e.past.vram.layers.shapes.fixed else 1  # linear attention can go on from a return point only
    check("changed in the middle", [talk.copy()], changed, more, len(prompt) - 1500 // points * points)
    var begin = common(prompt, talk_2.prompt)  # the template's own words
    if len(e.past.vram.layers.shapes.near) and len(talk_2.prompt) + len(talk_2.answer) > e.past.vram.layers.shapes.circle:
        begin = 0  # their windows are gone
    check("another conversation", [talk_2.copy()], prompt, more, len(prompt) - begin)
    check("the same prompt again", [talk.copy()], prompt, more, max(tail, 1))
    check("back to the first of two", [talk.copy(), talk_2.copy()], next_one, some, len(question))
    var third = Talk(next_one.copy(), answer.copy())
    check("back and forth", [talk.copy(), talk_2.copy(), third^, Talk(talk_2.prompt.copy(), [])], plus(plus(next_one, answer), question), short, len(question))
    # what a model thinks before its answer is left out of its next question
    var thought = List[Int]()
    while len(thought) < (e.past.vram.layers.shapes.circle + 100 if e.past.vram.layers.shapes.circle else 1000):  # so long that the windows before it are overwritten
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
    if e.past.vram.layers.shapes.fixed:  # it also stops shortly before the end of what it is given
        cuts.clear()
        places = with_a_beginning(e, known, len(same) + len(other))
    check("a third one with the same beginning", ones, plus(same, other), more, len(same) + len(other) - known, exact=not e.past.vram.layers.shapes.fixed, cuts=cuts, places=places)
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
    # with any amount of RAM both come to their end, and nothing is read in vain: once each threw out the other for ever (docs/log/real-work.md)
    def numbers(n: Int, step: Int) {imm} -> List[Int]:
        """The common beginning, and then others up to `n`."""
        var out = List[Int](Span(prompt)[: 1000])
        while len(out) < n:
            out.append((len(out) * step) % 1000)
        return out^

    var before = numbers(4000, 3)
    var long = numbers(4300, 7)
    var longer = numbers(6900, 11)
    ref shapes = e.past.vram.layers.shapes
    var whole_size = shapes.far_bytes(len(longer)) + 2 * shapes.one_point()
    var stuck = 0
    var in_vain = 0
    var changed_turns = 0
    var tried = 0
    for share in range(1, 17):  # of what one needs, in quarters
        for pieces in [2, 3]:
            for turned in [False, True]:
                var both: List[List[Int]] = [longer.copy(), long.copy()] if turned else [long.copy(), longer.copy()]
                var how = in_turns(e, before, both, whole_size * share // 4, pieces)
                stuck += Int(not how[0])
                in_vain += Int(how[1] > 0)
                changed_turns += how[2]
                tried += 1
    checks.say(
        stuck == 0 and in_vain == 0 and changed_turns > 0,
        String("two long questions in turns, with little RAM to much, ", tried, " times: ", stuck, " never ended, ", in_vain, " read something in vain; ", changed_turns, " changes"),
    )
    # a long conversation has a return point for every turn; those must not keep a short question waiting
    var turns_before = 40
    var last_one = shapes.far_bytes(150 * turns_before + 400) + 6 * shapes.one_point()
    var how = after_many_turns(e, last_one, turns_before)
    checks.say(
        how[0] and how[1] == 0 and how[2] <= max(tail, 4),
        String("a short question three times after ", turns_before, " turns: ", "let in" if how[0] else "NOT let in", ", ", how[1], " tokens read again, then ", how[2], " before the next question; ", how[3], " return points"),
    )
    checks.end()
