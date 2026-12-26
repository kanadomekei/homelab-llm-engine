"""Follows llama.cpp's answers and compares, at every step, how likely the next tokens are. Then compares the experts in VRAM with those in RAM.

Usage: test_answers PREPARED_FOLDER MODEL.gguf ANSWERS.json...    from make_reference.py, which has written the 20 likeliest tokens of every step
"""

from std.math import exp, log
from std.sys import argv, exit

from runtime.engine import *
from base.json import *
from text.picking import Logits, highest, likeliest
from base.system import read_text

comptime LENGTH = 4096
comptime LIKELY = -7.0  # of llama.cpp's tokens, those with more than 0.1%


def ids_of(v: Value) -> List[Int]:
    var out = List[Int]()
    for i in range(len(v)):
        out.append(v[i].number)
    return out^


struct Tally(Movable):
    var steps: Int
    var same: Int  # where the likeliest token is the same
    var off: Float64  # how far the log-probabilities are apart, added up over the steps

    def __init__(out self):
        self.steps = 0
        self.same = 0
        self.off = 0

    def add(mut self, e: Engine, top: Value) raises:
        """`top`: llama.cpp's [token, log-probability] pairs, the likeliest first."""
        var logits = Logits(unsafe_ptr=Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(e.logits.unsafe_ptr())), length=e.about.vocab)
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
        self.same += Int(likeliest(logits, 1)[0] == top[0][0].number)
        self.off += off / Float64(max(n, 1))

    def good(self) -> Bool:
        return self.same > self.steps * 95 // 100 and self.off < 0.1 * Float64(self.steps)

    def say(self, name: String):
        print(name, "- the likeliest token the same in", self.same, "of", self.steps, "steps, log-probabilities off by", Float64(Int(self.off / Float64(self.steps) * 1e4)) / 1e4, flush=True)


def different_experts(e: Engine) raises -> Tuple[Int, Int]:
    """How many matrices are in the slots, and how many of them are not the same as in RAM."""
    var state = e.gpu.enqueue_create_host_buffer[DType.int32](e.about.layers * STATE_WIDTH)
    state.enqueue_copy_from(e.state)
    e.gpu.synchronize()
    var held = 0
    var wrong = 0
    var with_experts = len(e.about.expert_files)
    var row = (e.about.layers - with_experts) * STATE_WIDTH  # the first layers may have none
    for l in range(with_experts):
        for part in range(2):
            var n = e.about.expert_bytes(part)
            var pool = e.gpu.enqueue_create_host_buffer[DType.uint8](e.slots * n)
            pool.enqueue_copy_from(e.pools[2 * l + part])
            e.gpu.synchronize()
            for slot in range(e.slots):
                var owner = Int(state[row + l * STATE_WIDTH + slot])  # the expert's number plus one, 0 for an empty slot
                if owner:
                    held += 1
                    var here = pool.unsafe_ptr().unsafe_offset(slot * n)
                    var there = e.experts[2 * l + part].unsafe_ptr().unsafe_offset((owner - 1) * n)
                    var same = True
                    for i in range(0, n, 16):
                        same = same and here.unsafe_load[width=16](i) == there.unsafe_load[width=16](i)
                    wrong += Int(not same)
    return (held, wrong)


def main() raises:
    var e = Engine(Model(String(argv()[1]), String(argv()[2])), Settings(LENGTH, keep=0))
    e.warm_up()
    var all = Tally()
    for file in range(3, len(argv())):
        var rows = parse(read_text(String(argv()[file])))
        for r in rows.items[]:
            var one = Tally()
            e.forget()
            var reading = Reading(e, ids_of(r["prompt"]))
            while not reading.next(e):
                pass
            var ids = ids_of(r["ids"])
            var at = len(reading.ids)
            for i in range(len(ids)):
                one.add(e, r["top"][i])
                if i + 1 < len(ids):
                    e.step(Span(ids)[i : i + 1], at + i)
            one.say("    " + r["id"].text)
            all.steps += one.steps
            all.same += one.same
            all.off += one.off
    all.say("OK   all" if all.good() else "FAIL all")
    var c = e.counters()
    var experts = different_experts(e)
    print("OK  " if experts[1] == 0 else "FAIL", experts[0], "matrices in VRAM,", experts[1], "not as in RAM;", c.copied, "of", c.needed, "experts copied")
    if experts[1] or not all.good():
        exit(1)
