"""Checks that calls keep to their tools. Usage: test_calls PREPARED_FOLDER CASES.json FORMAT_FOLDER.

The conversations in the cases have calls as the model's own template writes them: each of their tokens must fit. Then the same calls are
written with slips: whatever the model would rather say, what comes out must be calls that a program can use.
"""

from std.sys import argv, exit

from base.json import *
from base.system import read_text, seconds
from text.calls import CallForm
from text.forms import NOWHERE
from text.picking import Chance, Logits, Picker
from text.pieces import Says
from text.readers import AnswerReader
from text.tokenizer import Tokenizer

comptime SLIPS = ["]", ")", "}", '"', "}}", '"]', "({", "search", "\n", ">", "a", " ", "x\ny", "</", "'", ",", "<"]


struct Written(Movable):
    var ids: List[Int]
    var calls: Int
    var bad: String
    var over: Bool
    var making: Float64  # seconds that the form took

    def __init__(out self):
        self.ids = []
        self.calls = 0
        self.bad = ""
        self.over = False
        self.making = 0


def tools_of(messages: Value, strict: Bool) raises -> Value:
    """Those that a conversation calls, with the arguments that it gives them. `strict`: they take no others."""
    var all = new_object()
    for m in messages.items[]:
        for call in m.get("tool_calls").items[]:
            var f = call["function"]
            var name = f["name"].text
            var parts = all.get(name) if name in all else new_object()
            if f["arguments"].kind == Kind.OBJECT:
                for i in range(len(f["arguments"])):
                    parts.put(f["arguments"].keys[][i], new_object())
            all.put(name, parts^)
    var out = new_list()
    for i in range(len(all)):
        var about = new_object()
        about.put("properties", all[i])
        if strict:
            about.put("additionalProperties", Value.of(False))
        var f = new_object()
        f.put("name", Value.of(all.keys[][i]))
        f.put("parameters", about^)
        var tool = new_object()
        tool.put("function", f^)
        out.append(tool^)
    return out^


def turns(tok: Tokenizer, ids: List[Int]) -> List[List[Int]]:
    """What the model has written of a conversation: with headers its messages, else all from its first words on."""
    var begin = tok.encode("<|start|>assistant" if tok.family.headers else "<|im_start|>assistant")
    var out = List[List[Int]]()
    var ours = False
    for i in range(len(ids)):
        if ids[i] == begin[0] and (tok.family.headers or not ours):
            ours = List[Int](Span(ids)[i : min(i + len(begin), len(ids))]) == begin
            if ours:
                out.append([])
        if ours:
            out[len(out) - 1].append(ids[i])
            if not tok.family.headers and ids[i] in tok.ends:
                ours = False
    if not len(out):  # another family's marks
        return [ids.copy()]
    if not tok.family.headers:
        return out^
    var kept = List[List[Int]]()
    for t in out:
        var turn = t.copy()
        if turn[len(turn) - 1] != tok.mark("<|call|>"):
            turn.append(tok.mark("<|call|>"))
        kept.append(turn^)
    return kept^


def usable(name: String, arguments: String, tools: Value) -> Bool:
    try:
        var v = parse(arguments)
        for t in tools.items[]:
            if t["function"]["name"].text == name:
                var about = t["function"]["parameters"]
                for i in range(len(v)):
                    if "additionalProperties" in about and v.keys[][i] not in about["properties"]:
                        return False
                return v.kind == Kind.OBJECT
    except:
        pass
    return False


def write(tok: Tokenizer, ids: List[Int], tools: Value, slips: List[Int], mut chance: Chance, logits: Logits, often: Float64) raises -> Written:
    """Writes `ids`, and in its calls a slip now and then, which only `CallForm.pick` can stop."""
    var out = Written()
    var reader = AnswerReader(tok, [], tools)
    var since = seconds()
    var form = CallForm(tok, reader, tools)
    out.making = seconds() - since
    var picker = Picker()
    var name = String()
    var arguments = String()
    var i = 0
    var more = 0
    while i < len(ids) or (form.state != NOWHERE and more < 300):
        var token = ids[i] if i < len(ids) else slips[Int(chance.next() * Float64(len(slips)))]
        more += Int(i >= len(ids))
        if form.state != NOWHERE and often > 0:
            Pointer(to=logits)[].fill(0)
            for s in slips:
                logits[s] = Float32(1 + chance.next())
            logits[token] = 3
            var first = token
            if chance.next() < often:
                first = slips[Int(chance.next() * Float64(len(slips)))]
            token = form.pick(logits, tok, reader, picker, first)
        elif not form.fits(tok, reader, token) and not out.bad:
            out.bad = String("no way on with '", tok.decode_all([token]), "' after ", tok.decode_all(List[Int](Span(ids)[max(i - 30, 0) : i])))
        i += 1
        for p in reader.add(tok, token):
            if p.kind == Says.CALL:
                if name and not usable(name, arguments, tools):
                    out.bad = name + " " + arguments
                name = p.text
                arguments = ""
                out.calls += 1
            elif p.kind == Says.ARGUMENTS:
                arguments += p.text
        form.note(tok, reader, token)
        if often > 0 and not (form.state != NOWHERE) and i >= len(ids):
            break
    out.over = form.state == NOWHERE
    if out.over and name and not usable(name, arguments, tools):
        out.bad = name + " " + arguments
    return out^




def main() raises:
    var tok = Tokenizer(String(argv()[1]))
    var cases = parse(read_text(String(argv()[2])))["chat"]
    var slips = List[Int]()
    comptime for i in range(len(SLIPS)):
        slips.append(tok.encode(materialize[SLIPS[i]]())[0])
    slips.append(tok.ends[0])
    slips.append(tok.answer_ends[0])
    var numbers = List[Float32](length=len(tok.is_mark_), fill=0)
    var logits = Logits(unsafe_ptr=Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(numbers.unsafe_ptr())), length=len(numbers))
    var chance = Chance(1)
    var wrong = 0
    var calls = 0
    var held = 0
    var cut = 0
    var bad = 0
    var took = 0.0
    for i in range(len(cases)):
        if cases[i][3].kind != Kind.TEXT:
            continue
        for strict in [False, True]:
            var tools = tools_of(cases[i][0], strict)
            if not len(tools):
                continue
            for turn in turns(tok, numbers_of(cases[i][4])):
                var w = write(tok, turn, tools, slips, chance, logits, 0)
                calls += w.calls
                if w.bad:
                    wrong += 1
                    if wrong <= 5:
                        print("  ", i, w.bad)
                var s = write(tok, turn, tools, slips, chance, logits, 0.2)
                took = max(took, s.making)
                held += s.calls
                cut += Int(not s.over)
                if s.bad:
                    bad += 1
                    if bad <= 5:
                        print("  ", i, s.bad)
    print("OK  " if not wrong and calls else "FAIL", "calls as the template writes them:", calls, "calls,", wrong, "conversations with one that does not fit")
    print("OK  " if not bad and held else "FAIL", "calls with slips:", held, "calls,", bad, "conversations with one that cannot be used,", cut, "cut off; a form took at most", Int(took * 1e6), "us")
    if wrong or bad or not calls:
        exit(1)
