"""Checks the arithmetic in engine/plan/ that decides who gets how much memory, against the same counted one by one. Which place a conversation
goes on from is checked by test_places. And what the engine makes of a measurement. Usage: test_plan."""

from std.sys import exit

from base.system import MIB
from chance import Chance, say
from device import CONTEXT, SPARE
from plan.budget import *
from plan.shapes import Memory, Shapes
from runtime.measuring import working_bytes

comptime TIMES = 3000


def some_layers(mut chance: Chance, kinds: String) raises -> List[Memory]:
    """In any order. `kinds`: a = remembers everything, w = has a window, f = has a fixed size."""
    var out = List[Memory]()
    var types: List[String] = ["bf16", "fp8"]
    for _ in range(1 + chance.below(12)):
        var kind = chance.below(kinds.byte_length())
        if kinds.as_bytes()[kind] == 97:  # a
            out.append(Memory("all", types[chance.below(2)], [2, 4096, 1 + chance.below(4), 1 + chance.below(64)]))
        elif kinds.as_bytes()[kind] == 119:  # w
            out.append(Memory("window", types[chance.below(2)], [2, 1024, 1 + chance.below(4), 1 + chance.below(64)]))
        else:
            out.append(Memory("fixed", "f32", [1 + chance.below(5000)]))
    return out^


def counted(m: Memory, first: Int, end: Int) -> Int:
    """Bytes of a layer's positions, added up one by one."""
    if m.fixed():
        return 4 * m.shape[0]
    var out = 0
    for _ in range(first, end):
        for _ in range(2 * m.shape[2]):  # keys and values of each head
            out += m.shape[3] * m.bytes
    return out


def byte_counts() raises -> Bool:
    var chance = Chance(1)
    for kinds in ["a", "aw", "af", "awf"]:
        for _ in range(TIMES // 30):
            var about = some_layers(chance, String(kinds))
            var window = 64
            var shapes = Shapes(about.copy(), window)
            var fixed = False
            for m in about:
                fixed = fixed or m.fixed()
            var end = 1 + chance.below(900)
            var first = chance.below(end)
            var far = 0
            var point = 0
            var least = 0
            var circle = 0
            for m in about:
                if m.kind == "all":
                    far += counted(m, 0, end)
                    continue
                # beside a layer of a fixed size, one with a window is saved with just the window before the end
                point += counted(m, max(end - window, 0) if fixed else first, end)
                least += counted(m, 0, window)
                if not m.fixed() and not fixed:
                    circle = m.shape[1]
            if (shapes.far_bytes(end), shapes.point_bytes(first, end), shapes.one_point()) != (far, point, least):
                return say(False, String("the bytes of a conversation with layers of the kinds ", kinds, ", from ", first, " to ", end))
            if shapes.fixed != fixed or shapes.window != (0 if fixed else window) or shapes.circle != circle:
                return say(False, String("what layers of the kinds ", kinds, " can go back to"))
    return say(True, "how many bytes a conversation and a return point take")


def vram_rule() raises -> Bool:
    """As many experts as fit, and no more; and it is an error if there is not room for one in every layer."""
    var chance = Chance(2)
    var refused = 0
    for _ in range(TIMES):
        var about = some_layers(chance, "awf")
        var weights = chance.below(4000) * MIB
        var step = chance.below(900) * MIB
        var drafts = chance.below(2) == 0
        var fixed = weights + step
        for m in about:
            fixed += counted(m, 0, 0 if m.fixed() else m.positions())
            if drafts and m.fixed():
                fixed += counted(m, 0, 0)
        if fixed != without_experts(about, weights, drafts=drafts, step=step):
            return say(False, "what the engine needs of the GPU's memory besides the experts")
        var most = chance.below(65) if chance.below(4) else 0
        var each = (1 + chance.below(300)) * MIB if most else 0
        var context = 200 * MIB
        var free = chance.below(12000) * MIB
        var fit = -1  # not even the rest
        for slots in range(most + 1):
            if context + fixed + LOST + slots * each <= free:
                fit = slots
        var what = String("with ", free // MIB, " MiB free, ", fixed // MIB, " needed and ", each // MIB, " for each of up to ", most, " experts, ")
        try:
            var slots = experts_that_fit(free, context, fixed, each, most)
            if slots != fit or (most and not slots) or for_max(fixed, slots, each) + context > free:
                return say(False, String(what, slots, " are taken and not ", fit))
        except:
            refused += 1
            if fit > 0 or (fit == 0 and not most):
                return say(False, what + "the engine does not start")
    return say(100 < refused < TIMES - 100, String("as many experts as the GPU's memory has room for; ", refused, " times it was too little"))


def ram_rule() -> Bool:
    """The limit for conversations, with any amounts of RAM."""
    var chance = Chance(3)
    for _ in range(TIMES):
        var point = chance.below(200) * MIB
        var needs = chance.below(2) == 0
        var least = 2 * point if needs else 0
        var limit = 0
        for _ in range(6):  # questions
            var used = chance.below(limit // MIB + 1) * MIB
            var available = chance.below(20000) * MIB
            var new = ram_limit(limit, used, available, point, needs)
            var half = max(available - FOR_OTHERS, 0) // 2
            if new < limit or new < least or new < min(used + half, MOST_KEPT) or new > max(limit, least, min(used + half, MOST_KEPT)):
                var with_ = String("with ", available // MIB, " MiB of RAM free and ", used // MIB, " used")
                return say(False, String(with_, ", the limit goes from ", limit // MIB, " to ", new // MIB))
            limit = new
    return say(
        ram_limit(0, 0, 3 << 30, 63 * MIB, False) == 0
        and ram_limit(0, 0, 3 << 30, 63 * MIB, True) == 126 * MIB
        and ram_limit(0, 0, 6 << 30, 63 * MIB, True) == 512 * MIB
        and ram_limit(512 * MIB, 500 * MIB, 3 << 30, 63 * MIB, True) == 512 * MIB
        and ram_limit(126 * MIB, 0, 30 << 30, 63 * MIB, True) == 2048 * MIB,
        "the RAM for conversations grows when the PC has more, and never shrinks",
    )


def return_points() raises -> Bool:
    """How often a long prompt gets one: after every read if there is RAM for more than 32 of them, else more seldom."""
    var shapes = Shapes([Memory("fixed", "f32", [1000])], 0)
    var point = shapes.one_point()
    var good = reads_between_points(shapes, 33 * point) == 1 and reads_between_points(shapes, 32 * point) == 2
    good = good and reads_between_points(shapes, 2 * point) == 17 and reads_between_points(shapes, 0) > 32
    return say(good, "the less RAM, the fewer return points")


def measured_rule() raises -> Bool:
    """What a step needs, from how much of the GPU's memory was free before and after (runtime/measuring.mojo)."""
    var free, known, chunk = 9000 * MIB, 3000 * MIB, 2048
    var good = True
    for each in [100, 150_000, 600_000]:
        var found = working_bytes(free, free - known - CONTEXT - each * chunk, known, chunk)
        good = say(each <= found <= each + 1, String(each, " bytes for each token are measured as ", found)) and good
    for left in [free + MIB, free - known, free - known - CONTEXT, SPARE - MIB, 0]:  # others gave some back, or took some
        var refused = False
        try:
            _ = working_bytes(free, left, known, chunk)
        except:
            refused = True
        good = say(refused, String("with ", left // MIB, " of ", free // MIB, " MiB left, the measurement is refused")) and good
    for others in [-400 * MIB, 17 * MIB, 3000 * MIB, -MIB, 0, MIB]:  # another engine leaves SPARE, too: what is left says nothing then
        var refused = False
        try:
            _ = working_bytes(free, SPARE + 40 * MIB, known, chunk, others)
        except:
            refused = True
        good = say(refused == (abs(others) > MIB), String("others have ", others // MIB, " MiB more: refused, or not if that is little")) and good
    return good


def main() raises:
    var good = byte_counts()
    good = vram_rule() and good
    good = ram_rule() and good
    good = return_points() and good
    good = measured_rule() and good
    if not good:
        exit(1)
