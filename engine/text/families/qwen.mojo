"""Qwen3.6 and Qwen4: calls like <tool_call><function=weather><parameter=city>\\nOslo\\n</parameter></function></tool_call>."""

from base.json import *
from text.families.family import Family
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
        empty_lines=True,
    )


def cut(c: Cutter, t: Letters, i: Int) -> Int:
    return c.words(t, i, LETTER | MARK, 1)


def begin_call(name: String, in_thought: Bool) -> String:
    return ("</think>\n\n" if in_thought else "") + "<tool_call>\n<function=" + name + ">\n"


def calls(text: String, tools: Value) raises -> List[Piece]:
    """The arguments come without quotes, so their types are looked up in the tool's description."""
    var name = between(text, "<function=", ">", 0)
    if not name[0] or "\n" in name[0]:
        return []
    var types = tools.get(name[0])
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
        all.put(key[0], typed(String(x.removesuffix("\n")), types.get(key[0])))
    return [Piece(Says.CALL, name[0]), Piece(Says.ARGUMENTS, all.json())]


def typed(text: String, schema: Value) -> Value:
    """An argument written without quotes, as the type its tool asks for. Without one, a number, list or object is what it looks like."""
    var kinds = schema.get("type")
    if kinds.kind == Kind.TEXT and kinds.text == "string":
        return Value.of(text)
    if kinds.kind == Kind.LIST:
        for i in range(len(kinds)):
            if kinds[i].text == "string" and (len(kinds) == 1 or text != "null"):
                return Value.of(text)
    try:
        return parse(text)
    except:
        if text == "True" or text == "False":
            return Value.of(text == "True")
        return Value() if text == "None" else Value.of(text)
