"""Follows llama.cpp's answers and compares, at every step, how likely the next tokens are. Then compares the experts in VRAM with those in RAM.

Some models change their answers with the smallest rounding, also in llama.cpp (docs/log/qwen4.md). So where the file says how far llama.cpp
is from itself when it reads the same text in other pieces, we may be `AS_FAR` times as far from it, at the same steps.

Usage: test_answers PREPARED_FOLDER MODEL.gguf ANSWERS.json...    from make_reference.py, which has written the 20 likeliest tokens of every step
"""

from std.math import exp, log
from std.sys import argv, exit

from shared.cache_state import STATE_WIDTH
from runtime.engine import *
from runtime.reading import Reading
from base.json import *
from text.picking import Logits, highest, likeliest
from base.system import read_text

comptime LENGTH = 4096
comptime LIKELY = -7.0  # of llama.cpp's tokens, those with more than 0.1%
comptime NEAR = 0.1  # good enough for every model
comptime AS_FAR = 1.25  # with one of 256 experts broken in every layer, Qwen4 is 1.4 times as far; without, 1.1 times


struct Tally(Movable):
    var steps: Int
    var same: Int  # where the likeliest token is the same
    var off: Float64  # how far the log-probabilities are apart, added up over the steps
    var again: Int  # steps that llama.cpp has read twice
    var ours: Float64  # `off` at these
    var its: Float64  # llama.cpp's own
    var our_others: Int  # another likeliest token at these
    var its_others: Int

    def __init__(out self):
        self.steps = 0
        self.same = 0
        self.off = 0
        self.again = 0
        self.ours = 0
        self.its = 0
        self.our_others = 0
        self.its_others = 0

    def add(mut self, e: Engine, top: Value, its: Float64, its_same: Bool) raises:
        """`top`: llama.cpp's [token, log-probability] pairs, the likeliest first. `its`: how far it is from itself here; -1 if not known."""
        var logits = Logits(unsafe_ptr=Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(e.runner.logits.unsafe_ptr())), length=e.about.vocab)
        var best = Float64(highest(logits))
        var sum = 0.0
        for v in logits:
            sum += exp(Float64(v) - best)
        var off = 0.0
        var n = 0
        for i in range(len(top)):
            var right = top[i][1].as_float()
            if right > LIKELY:
                off += abs(Float64(logits[top[i][0].number]) - best - log(sum) - right)
                n += 1
        self.steps += 1
        var same = likeliest(logits, 1)[0] == top[0][0].number
        self.same += Int(same)
        off /= Float64(max(n, 1))
        self.off += off
        if its >= 0:
            self.again += 1
            self.ours += off
            self.its += its
            self.our_others += Int(not same)
            self.its_others += Int(not its_same)

    def add(mut self, other: Self):
        self.steps += other.steps
        self.same += other.same
        self.off += other.off
        self.again += other.again
        self.ours += other.ours
        self.its += other.its
        self.our_others += other.our_others
        self.its_others += other.its_others

    def good(self) -> Bool:
        var same = self.same > self.steps * 95 // 100 or Float64(self.our_others) < AS_FAR * Float64(self.its_others)
        return same and (self.off < NEAR * Float64(self.steps) or self.ours < AS_FAR * self.its)

    def say(self, name: String):
        def short(sum: Float64, n: Int) -> Float64:
            return Float64(Int(sum / Float64(n) * 1e4)) / 1e4

        var more = String()
        if self.again:
            more = String("; at ", self.again, " of them ", short(self.ours, self.again), ", llama.cpp from itself ", short(self.its, self.again), "; another token ", self.our_others, " and ", self.its_others, " times")
        print(name, "- the likeliest token the same in", self.same, "of", self.steps, "steps, log-probabilities off by", String(short(self.off, self.steps), more), flush=True)


def different_experts(e: Engine) raises -> Tuple[Int, Int]:
    """How many matrices are in the slots, and how many of them are not the same as in RAM."""
    if e.experts.stay:  # then none are in RAM
        return (0, 0)
    var state = e.runner.gpu.enqueue_create_host_buffer[DType.int32](e.about.layers * STATE_WIDTH)
    state.enqueue_copy_from(e.experts.state)
    e.runner.gpu.synchronize()
    var held = 0
    var wrong = 0
    var with_experts = len(e.about.expert_files)
    var row = (e.about.layers - with_experts) * STATE_WIDTH  # the first layers may have none
    for l in range(with_experts):
        for part in range(2):
            var n = e.about.expert_bytes(l, part)
            var pool = e.runner.gpu.enqueue_create_host_buffer[DType.uint8](e.experts.slots * n)
            pool.enqueue_copy_from(e.experts.here[2 * l + part])
            e.runner.gpu.synchronize()
            for slot in range(e.experts.slots):
                var owner = Int(state[row + l * STATE_WIDTH + slot])  # the expert's number plus one, 0 for an empty slot
                if owner:
                    held += 1
                    var here = pool.unsafe_ptr().unsafe_offset(slot * n)
                    var there = e.experts.there[2 * l + part].unsafe_ptr().unsafe_offset((owner - 1) * n)
                    var same = True
                    for i in range(0, n, 16):
                        same = same and here.unsafe_load[width=16](i) == there.unsafe_load[width=16](i)
                    wrong += Int(not same)
    return (held, wrong)


def main() raises:
    var e = Engine(Prepared(String(argv()[1]), String(argv()[2])), Settings(LENGTH, keep=0))
    e.warm_up()
    var all = Tally()
    for file in range(3, len(argv())):
        var rows = parse(read_text(String(argv()[file])))
        for r in rows.items[]:
            var one = Tally()
            e.past.forget()
            var reading = Reading(e, numbers_of(r["prompt"]))
            while not reading.next(e):
                pass
            var ids = numbers_of(r["ids"])
            var at = len(reading.ids)
            var its = List[Float64](length=len(ids), fill=-1)
            var its_same = List[Bool](length=len(ids), fill=True)
            if "wavering" in r:
                for w in r["wavering"].items[]:
                    its[w[0].number] = w[1].as_float()
                    its_same[w[0].number] = w[2].true()
            for i in range(len(ids)):
                one.add(e, r["top"][i], its[i], its_same[i])
                if i + 1 < len(ids):
                    e.step(Span(ids)[i : i + 1], at + i)
            one.say("    " + r["id"].text)
            all.add(one)
    all.say("OK   all" if all.good() else "FAIL all")
    var c = e.experts.counters()
    var experts = different_experts(e)
    print("OK  " if experts[1] == 0 else "FAIL", experts[0], "matrices in VRAM,", experts[1], "not as in RAM;", c.copied, "of", c.needed, "experts copied")
    if experts[1] or not all.good():
        exit(1)
