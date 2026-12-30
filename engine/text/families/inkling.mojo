"""Inkling 2: every part is a message, <|message_model|><|content_text|>text<|end_message|>. The mark after <|message_model|> says what it
is. A call has its tool's name between the two, and once more in what it writes: {"name":"weather","args":{"city":"Oslo"}}"""

from base.json import *
from text.families.family import Family
from text.grammar import ALWAYS, Grammar, allowed
from text.letters import Cutter, Letters
from text.pieces import *


def inkling() -> Family:
    return Family(
        thought=("<|content_thinking|>", "<|end_message|>"),
        end_thought=("<|end_message|><|message_model|><|content_text|>", "<|end_message|>"),
        call=("<|content_invoke_tool_json|>", "<|end_message|>"),
        cut=cut,
        begin_call=begin_call,
        calls=calls,
        form=form,
        message="<|message_model|>",
    )


def cut(c: Cutter, t: Letters, i: Int) -> Int:
    return c.gpt_4o(t, i)


def form(mut g: Grammar, tools: Value) raises -> Int:
    var all = List[Int]()
    for tool in tools.items[]:
        var name = g.every([g.text('"name"'), g.colon, g.text(tool["function"]["name"].json())])
        var args = g.every([g.text('"args"'), g.colon, g.object_with(allowed(tool))])
        all.append(g.inside("{", "}", g.every([name, g.comma, args])))
    return g.any(all^)


def begin_call(name: String, in_thought: Bool) -> String:
    return ("<|end_message|>" if in_thought else "") + "<|message_model|>" + name + "<|content_invoke_tool_json|>" + '{"name":"' + name + '","args":'


def calls(text: String, tools: Value) raises -> List[Piece]:
    """One that was cut off is left out."""
    try:
        var all = parse(text)
        var name = all.get("name")
        var given = all.get("args")
        if name.kind != Kind.TEXT or not name.text:
            return []
        return [Piece(Says.CALL, name.text), Piece(Says.ARGUMENTS, given.json() if given.kind == Kind.OBJECT else "{}")]
    except:
        return []
