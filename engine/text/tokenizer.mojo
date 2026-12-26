"""Text to tokens and back, and a conversation to the tokens that a model has learned. What it needs comes from models/shared/tokens.py."""

from std.collections import Dict

from core.json import *
from core.system import *
from text.template import render
from text.letters import Composer, Cutter, Letters

comptime NO_TOKEN = -1


struct PairTable(Movable):
    """Two neighbouring tokens -> what they become, and how soon. Half a million of them, looked up for every letter of a text."""

    var keys: List[UInt64]
    var values: List[UInt64]
    var mask: Int

    def __init__(out self, merges: Span[UInt32, _]):
        var size = 1
        while size < len(merges) // 3 * 2:
            size *= 2
        self.mask = size - 1
        self.keys = List[UInt64](length=size, fill=UInt64.max)
        self.values = List[UInt64](length=size, fill=0)
        for i in range(0, len(merges), 3):
            var key = UInt64(merges[i]) << 32 | UInt64(merges[i + 1])
            var at = self.place(key)
            self.keys[at] = key
            self.values[at] = UInt64(i // 3) << 32 | UInt64(merges[i + 2])

    @always_inline
    def place(self, key: UInt64) -> Int:
        var at = Int((key * 0x9E3779B97F4A7C15) >> 32) & self.mask
        while self.keys[at] != key and self.keys[at] != UInt64.max:
            at = (at + 1) & self.mask
        return at

    @always_inline
    def get(self, a: Int, b: Int) -> Int:
        """The order of this merge << 32 | the token it makes, or -1."""
        var key = UInt64(a) << 32 | UInt64(b)
        var at = self.place(key)
        return Int(self.values[at]) if self.keys[at] == key else -1


struct Next(ImplicitlyCopyable, Movable):
    """A merge that is possible: the earliest learned comes first, and of the same ones the leftmost."""

    var order: Int
    var at: Int
    var made: Int

    def __init__(out self, order: Int, at: Int, made: Int):
        self.order = order
        self.at = at
        self.made = made

    def before(self, other: Next) -> Bool:
        return self.order < other.order or (self.order == other.order and self.at < other.at)


struct Tokenizer(Movable):
    var file: Mapped  # tokens.bin
    var text_at: Int
    var ends_of: Span[UInt32, MutUntrackedOrigin]  # where each token's bytes end
    var is_mark_: List[Bool]
    var marks: List[List[Int]]  # those that begin with a byte, the longest first
    var merges: PairTable
    var bytes: List[Int]  # the token of each byte
    var letters: Dict[Int, Int]  # the token of a letter, for models that begin with letters
    var cutter: Optional[Cutter]
    var composer: Optional[Composer]
    var style: String  # gpt-oss, gemma, qwen or lfm
    var bos: String
    var ends: List[Int]  # tokens after which the model waits
    var answer_ends: List[Int]  # those of them that end an answer, not a call
    var efforts: Value
    var usual: Value  # how the model's makers pick tokens by chance
    var template: Value

    def __init__(out self, folder: String, about: Value) raises:
        var file = Mapped(folder + "/tokens.bin")
        var arrays = about["arrays"]

        def numbers(name: String) raises {imm} -> Span[UInt32, MutUntrackedOrigin]:
            var a = arrays[name]
            return file.numbers(a[0].number, a[1].number)

        self.text_at = file.address + arrays["text"][0].number
        self.ends_of = numbers("ends")
        self.merges = PairTable(numbers("merges"))
        self.bytes = List[Int]()
        for x in numbers("bytes"):
            self.bytes.append(Int(x))
        self.letters = Dict[Int, Int]()
        var pairs = numbers("letters")
        for i in range(0, len(pairs), 2):
            self.letters[Int(pairs[i])] = Int(pairs[i + 1])
        self.cutter = Cutter(numbers("kinds")) if "kinds" in arrays else Optional[Cutter]()
        self.composer = Composer(numbers("parts"), numbers("wholes"), numbers("classes")) if about["nfc"].true() else Optional[Composer]()
        self.style = about["style"].text
        self.bos = about["bos"].text
        self.ends = List[Int]()
        self.answer_ends = List[Int]()
        for i in range(len(about["ends"])):
            self.ends.append(about["ends"][i].number)
        for i in range(len(about["answer_ends"])):
            self.answer_ends.append(about["answer_ends"][i].number)
        self.efforts = about["efforts"]
        self.usual = about["usual"]
        self.template = about["template"]
        var marks = numbers("marks")
        self.file = file^
        self.is_mark_ = List[Bool](length=len(self.ends_of), fill=False)
        self.marks = List[List[Int]]()
        for _ in range(256):
            self.marks.append([])
        for x in marks:
            var word = self.word(Int(x))
            self.is_mark_[Int(x)] = True
            if len(word):
                ref same = self.marks[Int(word[0])]
                var i = 0
                while i < len(same) and len(self.word(same[i])) >= len(word):
                    i += 1
                same.insert(i, Int(x))

    # Tokens to text

    def word(self, token: Int) -> Span[UInt8, MutUntrackedOrigin]:
        """The bytes that a token writes; a mark's own name."""
        var a = Int(self.ends_of[token - 1]) if token else 0
        return Span[UInt8, MutUntrackedOrigin](unsafe_ptr=at(self.text_at + a), length=Int(self.ends_of[token]) - a)

    def is_mark(self, token: Int) -> Bool:
        """Whether it is no text."""
        return self.is_mark_[token]

    def decode_all(self, ids: List[Int]) -> String:
        """With the marks that are not text."""
        var out = List[UInt8]()
        for id in ids:
            out.extend(self.word(id))
        return readable(out)

    def is_end(self, token: Int) -> Bool:
        return token in self.ends

    # Text to tokens

    def merge(self, var ids: List[Int], mut out: List[Int]):
        """Joins neighbours as long as the model has learned to, always the earliest learned pair first."""
        var n = len(ids)
        if n < 2:
            out.extend(ids^)
            return
        var after = List[Int](capacity=n)
        var before = List[Int](capacity=n)
        for i in range(n):
            after.append(i + 1 if i + 1 < n else -1)
            before.append(i - 1)
        var heap = List[Next]()

        def push(x: Next) {mut heap}:
            heap.append(x)
            var i = len(heap) - 1
            while i and heap[i].before(heap[(i - 1) // 2]):
                heap.swap_elements(i, (i - 1) // 2)
                i = (i - 1) // 2

        for i in range(n - 1):
            var m = self.merges.get(ids[i], ids[i + 1])
            if m >= 0:
                push(Next(m >> 32, i, m & 0xFFFFFFFF))
        while len(heap):
            var top = heap[0]
            var last = heap.pop()
            if len(heap):
                heap[0] = last
                var i = 0
                while True:
                    var least = i
                    for child in range(2 * i + 1, min(2 * i + 3, len(heap))):
                        if heap[child].before(heap[least]):
                            least = child
                    if least == i:
                        break
                    heap.swap_elements(i, least)
                    i = least
            var a = top.at
            if ids[a] < 0 or after[a] < 0:
                continue
            var b = after[a]
            var m = self.merges.get(ids[a], ids[b])
            if m < 0 or m & 0xFFFFFFFF != top.made:  # one of the two has become something else
                continue
            ids[a] = top.made
            ids[b] = -1
            after[a] = after[b]
            if after[b] >= 0:
                before[after[b]] = a
                m = self.merges.get(ids[a], ids[after[a]])
                if m >= 0:
                    push(Next(m >> 32, a, m & 0xFFFFFFFF))
            if before[a] >= 0:
                m = self.merges.get(ids[before[a]], ids[a])
                if m >= 0:
                    push(Next(m >> 32, before[a], m & 0xFFFFFFFF))
        for id in ids:
            if id >= 0:
                out.append(id)

    def plain(self, s: Span[UInt8, _], mut out: List[Int]):
        """The tokens of a text without marks."""
        if len(s) == 0:
            return
        var ids = List[Int]()
        if not self.cutter:  # begins with letters, and a space is a letter of its own
            var t = Letters(s)
            for i in range(len(t.all)):
                var token = self.letters.get(0x2581 if t.all[i] == 32 else t.all[i], NO_TOKEN)
                if token != NO_TOKEN:
                    ids.append(token)
                else:
                    for b in s[t.begins[i] : t.begins[i + 1]]:
                        ids.append(self.bytes[Int(b)])
            self.merge(ids^, out)
            return
        var made = self.composer.value().nfc(s) if self.composer else List[UInt8](s)
        var t = Letters(made)
        var i = 0
        while i < len(t.all):
            var end = self.cutter.value().cut(t, i, self.style)
            var piece = List[Int](capacity=t.begins[end] - t.begins[i])
            for b in Span(made)[t.begins[i] : t.begins[end]]:
                piece.append(self.bytes[Int(b)])
            self.merge(piece^, out)
            i = end

    def encode(self, text: String) -> List[Int]:
        var s = text.as_bytes()
        var out = List[Int]()
        var from_ = 0
        var i = 0
        while i < len(s):
            var found = NO_TOKEN
            for mark in self.marks[Int(s[i])]:
                var word = self.word(mark)
                if i + len(word) <= len(s) and s[i : i + len(word)] == word:
                    found = mark
                    break
            if found == NO_TOKEN:
                i += 1
                continue
            self.plain(s[from_:i], out)
            out.append(found)
            i += len(self.word(found))
            from_ = i
        self.plain(s[from_:], out)
        return out^

    def mark(self, text: String) -> Int:
        return self.encode(text)[0]

    # Conversations

    def chat(self, messages: Value, tools: Value, effort: String) raises -> List[Int]:
        """The tokens of a conversation, ready for the next answer.

        `messages` as in OpenAI's API: {"role": ..., "content": text}, and for tools "tool_calls" (their arguments as objects),
        "tool_call_id", and "reasoning_content" for the thoughts before a call. `tools`: their descriptions.
        `effort`: how much to think, "none", "low", "medium" or "high". "" leaves it to the model.
        """
        var said = self.efforts[effort].own()
        if tools.true():
            said.put("tools", tools.copy())
        var all = new_list()
        for i in range(len(messages)):
            var m = messages[i].own()
            if not m.get("content").true():
                m.put("content", "")
            all.append(m^)
        said.put("messages", arranged(all) if self.style == "gpt-oss" else all^)
        said.put("add_generation_prompt", Value.of(True))
        said.put("bos_token", self.bos)
        return self.encode(render(self.template, said))

    def thinks_the_same(self, a: String, b: String) raises -> Bool:
        """Whether these two efforts make no difference to the model."""
        return self.efforts[a] == self.efforts[b]

    def instead_of_answer(self, tools: Bool) -> Tuple[Int, Int]:
        """The marks of a thought and of a call, if they can come in the place of an answer's first word, else -1."""
        if self.style == "gemma":
            return (self.mark("<|channel>"), self.mark("<|tool_call>") if tools else -1)
        if self.style == "qwen":
            return (-1, self.mark("<tool_call>") if tools else -1)
        if self.style == "lfm":
            return (-1, self.mark("<|tool_call_start|>") if tools else -1)
        return (-1, -1)

    def in_thought(self, prompt: List[Int]) -> Bool:
        """Whether `prompt` ends inside an unclosed `<think>` block."""
        var open = self.mark("<think>")
        var close = self.mark("</think>")
        for i in range(len(prompt) - 1, -1, -1):
            if prompt[i] == close:
                return False
            if prompt[i] == open:
                return True
        return False

    def begin_call(self, name: String, prompt: List[Int]) raises -> List[Int]:
        """What an answer to `prompt` begins with that calls this tool."""
        if self.style == "gemma":
            return self.encode("<|tool_call>call:" + name + "{")
        if self.style == "qwen":
            return self.encode(("</think>\n\n" if self.in_thought(prompt) else "") + "<tool_call>\n<function=" + name + ">\n")
        if self.style == "lfm":
            return self.encode(("</think>" if self.in_thought(prompt) else "") + "<|tool_call_start|>[" + name + "(")
        return self.encode("<|channel|>commentary to=functions." + name + " <|constrain|>json<|message|>")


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
