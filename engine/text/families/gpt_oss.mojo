"""gpt-oss: every part is a message with a header, <|start|>assistant<|channel|>final<|message|>text<|end|>. A call names its tool in the
header: to=functions.weather"""

from base.json import *
from text.families.family import Family
from text.grammar import ALWAYS, Grammar, allowed
from text.letters import Cutter, Letters
from text.pieces import *


def gpt_oss() -> Family:
    return Family(
        thought=("<|start|>", "<|message|>"),  # of a header
        end_thought=("<|end|><|start|>assistant<|channel|>final<|message|>", "<|end|><|start|>assistant"),
        call=("", ""),
        cut=cut,
        begin_call=begin_call,
        calls=no_calls,
        form=form,
        headers=True,
        header=header,
    )


def cut(c: Cutter, t: Letters, i: Int) -> Int:
    return c.gpt_4o(t, i)


def form(mut g: Grammar, tools: Value) raises -> Int:
    """The name in a header, and what comes after it there."""
    var names = List[Int]()
    for tool in tools.items[]:
        names.append(g.text(tool["function"]["name"].text))
    var more = g.every([g.one([(32, 32), (60, 60)]), g.times(g.one([(0, 255)]), 0, ALWAYS)])  # a blank or a mark
    return g.every([g.maybe(g.text("functions.")), g.any(names^), g.maybe(more)])


def begin_call(name: String, in_thought: Bool) -> String:
    return "<|channel|>commentary to=functions." + name + " <|constrain|>json<|message|>"


def no_calls(text: String, tools: Value) raises -> List[Piece]:
    return []  # a message is one


def header(text: String) -> Tuple[Says, String]:
    """See `Family`."""
    var to = after(text, "to=", ".-")
    if to.startswith("functions.") and to != "functions.":
        var short = without(to, 10)
        to = short^
    if to:
        return (Says.ARGUMENTS, to)
    return (Says.THINKING if after(text, "<|channel|>") == "analysis" else Says.ANSWER, "")


def after(text: String, mark: String, also: String = "") -> String:
    """The first name that stands after `mark`: letters, digits, _ and what is in `also`. There may be blanks between."""
    var s = text.as_bytes()
    var m = mark.as_bytes()
    for i in range(len(s) - len(m)):
        if s[i : i + len(m)] != m:
            continue
        var from_ = i + len(m)
        while not also and from_ < len(s) and is_blank(s[from_]):
            from_ += 1
        var end = from_
        while end < len(s) and (is_name(s[end]) or chr(Int(s[end])) in also):
            end += 1
        if end > from_:
            return text_of(s[from_:end])
    return ""
