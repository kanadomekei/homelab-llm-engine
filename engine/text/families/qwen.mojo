"""Qwen3.6 and Qwen4: calls like <tool_call><function=weather><parameter=city>\\nOslo\\n</parameter></function></tool_call>."""

from base.json import *
from text.families.family import Family
from text.grammar import ALWAYS, Grammar, allowed
from text.kinds import A_TEXT, Kinds, UNSAID, kind_of
from text.letters import Cutter, LETTER, Letters, MARK
from text.pieces import *


def qwen() -> Family:
    return Family(
        thought=("<think>", "</think>"),
        end_thought=("</think>\n\n", "</think>\n\n"),
        call=("<tool_call>", "</tool_call>"),
        cut=cut,
        begin_call=begin_call,
        calls=calls,
        form=form,
        empty_lines=True,
    )


def cut(c: Cutter, t: Letters, i: Int) -> Int:
    return c.words(t, i, LETTER | MARK, 1)


def form(mut g: Grammar, tools: Value) raises -> Int:
    var blanks = g.times(g.one([(10, 10), (32, 32)]), 0, 4)
    var value = g.until("</parameter>")
    var any_key = g.times(g.one([(33, 61), (63, 255)]), 1, ALWAYS)
    var all = List[Int]()
    for tool in tools.items[]:
        var keys = List[Int]()
        var only = allowed(tool)
        if only:
            for key in only.value():
                keys.append(g.text(key))
        else:
            keys.append(any_key)
        var arguments = g.times(g.every([g.text("<parameter="), g.any(keys^), g.text(">"), value, blanks]), 0, ALWAYS)
        all.append(g.every([blanks, g.text("<function=" + tool["function"]["name"].text + ">"), blanks, arguments, g.text("</function>"), blanks]))
    return g.any(all^)


def begin_call(name: String, in_thought: Bool) -> String:
    return ("</think>\n\n" if in_thought else "") + "<tool_call>\n<function=" + name + ">\n"


def calls(text: String, tools: Value) raises -> List[Piece]:
    """The arguments come without quotes, so their types are looked up in the tool's description."""
    var name = between(text, "<function=", ">", 0)
    if not name[0] or "\n" in name[0]:
        return []
    var about = tools.get(name[0])
    var all = new_object()
    var place = 0
    while True:  # <parameter=name>\nvalue\n</parameter>
        var key = between(text, "<parameter=", ">", place)
        if key[1] < 0:
            break
        place = key[1]
        if not key[0] or "\n" in key[0]:
            continue
        var value = between(text, "", "</parameter>", place)
        if value[1] < 0:
            break
        place = value[1]
        var x = String(value[0].removeprefix("\n"))
        all.put(key[0], typed(String(x.removesuffix("\n")), about.get("properties").get(key[0]), about))
    return [Piece(Says.CALL, name[0]), Piece(Says.ARGUMENTS, all.json())]


def typed(text: String, schema: Value, about: Value) -> Value:
    """An argument written without quotes, as a kind that its tool takes. Where a text is one of these, it is anything else only if that is one
    of them too. If nothing is said, a number, list or object is what it looks like. `about`: where a '$ref' of the schema looks."""
    var said = Kinds(about)
    var kinds = said.of(schema)
    if kinds & A_TEXT and text in said.texts:
        return Value.of(text)
    if kinds & A_TEXT and kinds != UNSAID:
        var others = kinds & ~A_TEXT  # a text stays as it was written, also one that stands in quotes
        if others:
            try:
                var v = parse(text)
                if others & kind_of(v):
                    return v^
            except:
                pass
        return Value.of(text)
    try:
        return parse(text)
    except:
        if text == "True" or text == "False":
            return Value.of(text == "True")
        return Value() if text == "None" else Value.of(text)
