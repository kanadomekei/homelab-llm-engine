"""Checks that conversations come back from the SSD as they were, and that nothing goes wrong when a file there cannot be used.

Usage: test_saved PREPARED_FOLDER MODEL.gguf ANSWERS_LONG.json EMPTY_FOLDER
"""

from std.sys import argv

from base.system import File, Writer
from follow import *
from memory.disk import Disk
from plan.places import OVERLAP, common

comptime CHUNK = 512


def main() raises:
    var about = Prepared(String(argv()[1]), String(argv()[2]))
    about.chunk = CHUNK
    var folder = String(argv()[4])
    var identity = about.identity
    var e = Engine(about^, Settings(7200, keep=1 << 30, saved=folder))
    var texts = Texts(String(argv()[3]))
    var talk = texts.talk.copy()
    var talk_2 = texts.talk_2.copy()
    var question = texts.question.copy()
    var checks = Checks()
    var some = List[Int](Span(talk.answer)[:32])
    _ = follow(e, Talk(List[Int](Span(talk.prompt)[:600]), []), again=True)  # a warm-up
    e.past.forget()

    def start_again() raises {mut e, imm folder, imm identity}:
        """As a new engine would begin."""
        e.past.forget()
        e.past.disk = Disk(folder, identity)

    def check(name: String, ids: List[Int], to_read: Int, places: List[Int] = []) raises {mut e, mut checks, imm some}:
        """Asks this now, and compares with reading all of it, which the SSD must not help with."""
        var one = Talk(ids.copy(), some.copy())
        var ours = follow(e, one, again=False)
        var usual = e.past.disk.files.copy()
        e.past.disk.files.clear()
        var whole = in_the_same_pieces(e, one, places) if len(places) else follow(e, one, again=True)
        e.about.chunk = 300
        var others = follow(e, one, again=True)
        e.about.chunk = CHUNK
        e.past.disk.files = usual^
        checks.as_good(name, ours, whole, others, to_read, len(ids))

    var next_one = plus(plus(talk.prompt, talk.answer), question)
    var next_two = plus(plus(talk_2.prompt, talk_2.answer), question)
    var tail = e.past.tail
    _ = follow(e, talk, again=False, keep=False)
    var t = seconds()
    var n = e.past.store()
    checks.say(n == 1, String("one conversation written in ", Int((seconds() - t) * 1e3), " ms"))
    start_again()
    checks.say(len(e.past.disk.files) == 1, "it is there when the engine starts again")
    checks.say(follow(e, talk, again=False, keep=False).read == max(tail, 1), "the same prompt needs no reading")
    checks.say(e.past.store() == 0, "and is not written once more")
    start_again()
    var fixed = Bool(e.past.vram.layers.shapes.fixed)  # then all can be read in the same pieces, to be the same bit for bit
    var pieces_one = after(e, talk, len(next_one)) if fixed else List[Int]()
    var pieces_two = after(e, talk_2, len(next_two)) if fixed else List[Int]()
    check("its next question", next_one, len(question), pieces_one)

    # the conversation that is in VRAM when another one comes from the SSD must go to RAM
    start_again()
    _ = follow(e, talk_2, again=False, keep=False)
    checks.say(follow(e, Talk(next_one.copy(), []), again=False, keep=False).read == len(question), "from the SSD, while another one is in VRAM")
    check("and back to that one", next_two, len(question), pieces_two)

    # both are written, also the one that is only in RAM
    start_again()
    _ = follow(e, talk_2, again=False, keep=False)
    _ = follow(e, Talk(next_one.copy(), []), again=False, keep=False)
    checks.say(e.past.store(1) == 1 and e.past.store(1) == 1 and e.past.store(1) == 0, "two conversations written one by one, the first one in place of its older state")
    checks.say(len(e.past.disk.files) == 2, "and they are known at once")
    start_again()
    checks.say(len(e.past.disk.files) == 2, "both are there")
    check("the one that was in RAM", next_two, len(question), pieces_two)

    # where the instructions end that two conversations have in common
    var same = List[Int](Span(talk.prompt)[:2400])
    start_again()
    _ = follow(e, Talk(plus(same, question), some.copy()), again=False, keep=False)
    _ = follow(e, Talk(plus(same, List[Int](Span(talk_2.prompt)[400:500])), some.copy()), again=False, keep=False)
    _ = e.past.store()
    start_again()
    var third = plus(same, List[Int](Span(talk.prompt)[2600:2700]))
    var alike = common(plus(same, question), third)
    check("a third one with the same beginning", third, len(third) - alike, with_a_beginning(e, alike, len(third)) if fixed else List[Int]())

    # an answer that is left out of the next question: what the window's layers know is cut short before it is written
    start_again()
    _ = follow(e, talk, again=False, keep=False)
    _ = follow(e, talk_2, again=False, keep=False)
    var without = plus(talk.prompt, question)
    _ = follow(e, Talk(without.copy(), some.copy()), again=False, keep=False)
    _ = e.past.store()
    start_again()
    var more = plus(plus(without, some), List[Int](Span(talk_2.prompt)[500:600]))
    check("after an answer that was left out", more, 100)
    start_again()
    check("and back to before that", plus(talk.prompt, List[Int](Span(talk_2.prompt)[500:600])), 100 + tail)

    # files that cannot be used
    start_again()
    var files = len(e.past.disk.files)
    var broken = e.past.disk.path(e.past.disk.files[0].slot)
    var half = List[UInt8](length=100_000, fill=0)
    if not File(broken).read(Int(half.unsafe_ptr()), len(half), 0):
        raise Error("cannot read ", broken)

    def cut_off() raises {imm}:
        var w = Writer(broken)
        w.write(Int(half.unsafe_ptr()), len(half))

    for i in range(files):  # they shrink after the engine has looked at them
        broken = e.past.disk.path(e.past.disk.files[i].slot)
        cut_off()
    _ = follow(e, talk_2, again=False, keep=False)
    # the few tokens the two begin with are still in VRAM, except where layers have already forgotten them
    ref shapes = e.past.vram.layers.shapes
    var forgotten = len(shapes.near) > 0 and shapes.window + OVERLAP < len(talk_2.prompt)
    var known = 0 if forgotten else common(next_one, talk_2.prompt)
    check("a file that has become unreadable: all is read", next_one, len(next_one) - known)
    start_again()
    checks.say(len(e.past.disk.files) == 0, "files that are not whole are none")
    e.past.disk = Disk(folder, identity)
    _ = follow(e, talk, again=False, keep=False)
    _ = e.past.store()
    checks.say(len(Disk(folder, identity).files) == 1 and len(Disk(folder, identity + 1).files) == 0, "another preparation of the model does not use them")
    e.past.disk = Disk("/proc/nothing", identity)
    try:
        _ = e.past.store()
        checks.say(False, "a folder that cannot be written")
    except problem:
        checks.say(True, String("a folder that cannot be written: ", problem))
    checks.say(follow(e, talk, again=False, keep=False).read == max(tail, 1), "and the conversation is still there")
    checks.end()
