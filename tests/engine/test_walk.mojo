"""Goes through conversations in no order, as many programs at once do: goes on, goes back, takes another way, leaves an answer out, writes
drafts that are wrong, ends the engine and starts it again. Every answer must still be the one that reading all of it anew gives.

Usage: test_walk PREPARED_FOLDER MODEL.gguf ANSWERS_LONG.json EMPTY_FOLDER [STEPS] [SEED]
"""

from std.sys import argv

from follow import *
from runtime.runner import TRIED
from memory.disk import Disk

comptime SHOWN = 4  # tokens whose logits are compared after every question


struct Chance(Movable):
    var at: UInt64

    def __init__(out self, seed: Int):
        self.at = UInt64(seed) * 0x9E3779B97F4A7C15 + 1

    def below(mut self, n: Int) -> Int:
        self.at = self.at * 6364136223846793005 + 1442695040888963407
        return Int((self.at >> 33) % UInt64(n))


def main() raises:
    var steps = atol(argv()[5]) if len(argv()) > 5 else 40
    var chance = Chance(atol(argv()[6]) if len(argv()) > 6 else 1)
    var about = Prepared(String(argv()[1]), String(argv()[2]))
    var folder = String(argv()[4])
    var identity = about.identity
    var e = Engine(about^, Settings(12000, keep=400 << 20, saved=folder))  # so little that conversations are forgotten, too
    e.warm_up()
    var texts = Texts(String(argv()[3]))
    var words = plus(plus(texts.talk.prompt, texts.talk_2.prompt), texts.talk.answer)
    var checks = Checks()

    def some(mut chance: Chance, most: Int) raises {imm} -> List[Int]:
        var n = 1 + chance.below(most)
        var from_ = chance.below(len(words) - n)
        return List[Int](Span(words)[from_ : from_ + n])

    var talks: List[List[Int]] = [List[Int](Span(words)[:700])]
    var asked = List[Talk]()
    var ours = List[Followed]()
    var cuts = List[List[Int]]()  # where our reading of each was cut
    var texts_read = List[List[Int]]()  # all the tokens of each, with the rest of its answer
    var histories = List[List[Int]]()  # and all the places where the reading of these was cut, from the first token on
    var starts = 0
    var spared = 0
    var total = 0
    for _ in range(steps):
        var which = chance.below(len(talks))
        var ids = talks[which].copy()
        var how = chance.below(10)
        if how < 3 or len(ids) > 8000:  # another way from somewhere
            ids.shrink(min(1 + chance.below(len(ids)), 6000))
        elif how == 3:  # the end is written a little differently
            ids.shrink(max(len(ids) - 1 - chance.below(20), 1))
        ids.extend(Span(some(chance, 1500 if chance.below(3) == 0 else 60)))
        var one = Talk(ids.copy(), some(chance, 1).copy())
        one.answer = List[Int](Span(words)[1000 : 1000 + SHOWN - 1])
        var answer = follow(e, one, again=False)
        spared += len(ids) - answer.read
        total += len(ids)
        asked.append(one.copy())
        var begin = len(ids) - answer.read
        var places: List[Int] = [begin]
        for place in [e.past.vram.now.shared, max(len(ids) - e.past.tail, begin), len(ids)]:
            if place > places[len(places) - 1]:
                places.append(place)
        var history = List[Int]()
        for j in reversed(range(len(texts_read))):  # what was not read again came from the last one that begins like this and was cut here
            if begin > 0 and begin in histories[j] and len(texts_read[j]) >= begin and Span(texts_read[j])[:begin] == Span(ids)[:begin]:
                for place in histories[j]:
                    if place < begin:
                        history.append(place)
                break
        history.extend(Span(places))
        cuts.append(places^)
        ours.append(answer^)
        ids.extend(Span(one.answer))
        var at = len(ids)
        var more = some(chance, 200)
        for t in more:  # the rest of the answer, with a wrong draft now and then
            if chance.below(4) == 0:
                var draft = List[Int](length=TRIED, fill=t)
                e.try_out(draft, at, True)
                e.take_back(draft, at, 1, go_on=True)
            else:
                e.step([t], at)
            at += 1
        for place in range(len(asked[len(asked) - 1].prompt) + 1, at + 1):
            history.append(place)
        histories.append(history^)
        texts_read.append(plus(ids, more))
        if chance.below(3):
            ids.extend(Span(more))  # else the next question leaves it out
        if len(talks) < 6 and chance.below(2):
            talks.append(ids^)
        else:
            talks[which] = ids^
        if chance.below(6) == 0:  # the engine ends and starts again
            _ = e.past.store()
            e.past.forget()
            e.past.disk = Disk(folder, identity)
            starts += 1
    e.past.disk = Disk("", identity)

    # the measure is how much it matters to read all in other pieces
    var chunk = e.about.chunk
    var sums = (0.0, 0.0)
    var tops = (0.0, 0.0)
    var n = 0.0  # questions that count: not those shown to be the same bit for bit
    for i in range(len(asked)):
        var whole = follow(e, asked[i], again=True)
        e.about.chunk = 300
        var others = follow(e, asked[i], again=True)
        e.about.chunk = chunk
        var c = compare(ours[i], whole)
        var usual = compare(others, whole)
        if c[1] > 0.5 + 2 * usual[1]:  # one text can depend on where exactly it is cut: this one is, where we went on
            var history = List[Int]()
            for place in histories[i]:
                if place <= len(asked[i].prompt):
                    history.append(place)
            if compare(ours[i], in_the_same_pieces(e, asked[i], history))[2]:
                print("     question", i + 1, "is off by", c[1], "- and the same bit for bit when all is read in the pieces it was read in")
                continue
            var cut = in_the_same_pieces(e, asked[i], cuts[i])
            usual = compare(cut, whole)
            var left = compare(ours[i], cut)
            print("     question", i + 1, "cut at", String(cuts[i]), "is off by", usual[1], "- and we are off from that by", left[1], "(all equal)" if left[2] else "")
            if left[2]:
                continue
        if c[1] > 0.5 + 2 * usual[1]:
            checks.say(False, String("question ", i + 1, " of ", len(asked[i].prompt), " tokens, ", ours[i].read, " of them read: off by ", c[1], ", in other pieces ", usual[1]))
        sums = (sums[0] + c[1], sums[1] + usual[1])
        tops = (tops[0] + c[0], tops[1] + usual[0])
        n += 1
    print(t"     {len(asked)} questions, {starts} new starts, {100 * spared // total}% of the tokens not read again")
    checks.say(
        sums[0] / n < 0.1 + 1.5 * sums[1] / n and tops[0] / n > tops[1] / n - 0.08,
        String("same top token ", Int(100 * tops[0] / n), "%, off by ", sums[0] / n, " (in other pieces ", Int(100 * tops[1] / n), "%, ", sums[1] / n, ")"),
    )
    checks.end()
