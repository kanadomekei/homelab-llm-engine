"""gpt-oss: every part is a message with a header, <|start|>assistant<|channel|>final<|message|>text<|end|>. A call names its tool in the
header: to=functions.weather"""

from base.json import *
from text.families.family import Family
from text.letters import Cutter, Letters
from text.pieces import *


def gpt_oss() -> Family:
    return Family(
        thought=("<|start|>", "<|message|>"),  # of a header
        call=("", ""),
        cut=cut,
        arranged=arranged,
        begin_call=begin_call,
        calls=no_calls,
        headers=True,
    )


def cut(c: Cutter, t: Letters, i: Int) -> Int:
    return c.gpt_4o(t, i)


def begin_call(name: String, in_thought: Bool) -> String:
    return "<|channel|>commentary to=functions." + name + " <|constrain|>json<|message|>"


def no_calls(text: String, tools: Value) raises -> List[Piece]:
    return []  # a message is one


def header(text: String) -> Tuple[Int, String]:
    """What a message is, and the tool it calls."""
    var to = after(text, "to=", ".-")
    if to.startswith("functions.") and to != "functions.":
        var short = without(to, 10)
        to = short^
    if to:
        return (ARGUMENTS, to)
    return (THINKING if after(text, "<|channel|>") == "analysis" else ANSWER, "")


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


def arranged(messages: Value) raises -> Value:
    """gpt-oss's template knows one call for each message, and its result right after it. Thoughts stay only before a call."""
    var done = List[String]()
    var out = new_list()
    for i in range(len(messages)):
        var m = messages[i]
        var calls = m.get("tool_calls")
        if m["role"].text == "tool" and m.get("tool_call_id").text in done:
            continue
        if not calls.true():
            var plain = new_object()
            plain.put("role", m["role"])
            plain.put("content", m["content"])
            out.append(plain^)
            continue
        for k in range(len(calls)):
            var before = String()
            if k == 0:
                before = m.get("reasoning_content").text
                if m["content"].true():
                    before += ("\n\n" if before else "") + m["content"].text
            var one = new_object()
            one.put("role", "assistant")
            one.put("content", "")
            one.put("thinking", before^)
            one.put("tool_calls", Value.of([calls[k]]))
            out.append(one^)
            var id = calls[k].get("id")
            for r in range(len(messages) - 1, -1, -1):  # the last one, if there are several
                if messages[r]["role"].text == "tool" and messages[r].get("tool_call_id") == id:
                    done.append(id.text)
                    out.append(messages[r])
                    break
    return out^
