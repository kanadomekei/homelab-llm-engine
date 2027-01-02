"""Decides where a conversation can go on, and what must be saved for that. What a return point has saved can be of any
type here (`Saved`): memory/vram.mojo moves the data.

Layers that see only the last `window` tokens keep little more than those, in a circle (shapes.mojo). To go back further, the engine
leaves return points: the window before a position, saved to RAM just before new tokens would overwrite it.

Layers with a memory of fixed size go on only from where they are, or from a return point. The next question often begins a little
before the end of the last one (the template's words that start an answer are not repeated), so the engine makes a stop there, `tail`
tokens before the end, and leaves one.

Programs begin every conversation with the same long instructions. Where those end shows only when a second conversation parts from the
first: if there is no way back to that place, it is read once more, and gets a return point this time (`shared`).
"""

comptime TAIL = 4  # tokens that start an answer and may be missing or different later: as many as any template leaves out of an ordinary next question (docs/design.md)
comptime LEAST = 256  # a conversation that would lose fewer tokens than this is not worth a move
comptime FEW = 5  # return points that a conversation has on the SSD, and that it keeps in RAM before another one is forgotten
comptime OVERLAP = 32  # the next question may write the last one's end differently, so a return point reaches back a little further


def common(a: List[Int], b: List[Int]) -> Int:
    """How many tokens at the beginning are the same."""
    var n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def is_earlier_state(asked: Int, tokens: Int, same: Int) -> Bool:
    """Whether a conversation of `tokens` tokens goes on in another one that shares its first `same`, which can then take its place. If so, the
    other one has all of its last question, which ended at `asked`, but for the words of the template that start an answer.
    What came after the question does not count: a model's thought is left out of the next one. If the question has not been read to its end,
    the other one must have all that was read.

    A margin larger than those words would be as long as a short question: then any conversation would be a later state of one that began
    with "Hi"."""
    return same >= min(asked - TAIL, tokens)


def back_to(first: Int, end: Int, position: Int, window: Int) -> Int:
    """The latest position up to `position` that layers with a window can go on from, if they are known from `first` to `end`; or -1."""
    var at = min(position, end)
    return at if first == 0 or at >= first + window else -1


struct Point[Saved: Copyable & Deinitable](Copyable, Movable):
    """What the layers that do not remember everything know from position `first` to `end`. Copies share what is saved, and have
    the same `number`."""

    var first: Int
    var end: Int
    var saved: Self.Saved
    var number: Int

    def __init__(out self, first: Int, end: Int, var saved: Self.Saved, number: Int):
        self.first = first
        self.end = end
        self.saved = saved^
        self.number = number

    def back_to(self, position: Int, window: Int) -> Int:
        """The latest position up to `position` that these layers can go on from, or -1."""
        return back_to(self.first, self.end, position, window)


struct Kept[Saved: Copyable & Deinitable](Copyable, Movable):
    """A whole conversation in RAM. `saved` are the layers that see everything."""

    var tokens: List[Int]
    var asked: Int  # where its last question ended
    var saved: Self.Saved
    var points: List[Point[Self.Saved]]
    var began: Int  # where that question began, as `Now.began`
    var shared: Int  # as `Now.shared`
    var waits: Int  # its answer goes on later: the lowest number first. 0 if it has none

    def __init__(out self, var tokens: List[Int], asked: Int, var saved: Self.Saved, var points: List[Point[Self.Saved]]):
        self.tokens = tokens^
        self.asked = asked
        self.saved = saved^
        self.points = points^
        self.began = asked
        self.shared = 0
        self.waits = 0


def best_points[Saved: Copyable & Deinitable](k: Kept[Saved], parts: List[Int], window: Int, most: Int = FEW) -> List[Int]:
    """The return points of a conversation that are missed most, as each of them takes much room: at most `most`, in the order of their ends. First those that the next question is likely to need: for the end, for the last question and a little before its end, and for where
    that began, to ask it in another way. Then those for `parts`, where others part from this conversation: a new one may begin like them. If
    there is room for more, those that lie far apart."""
    ref points = k.points
    var left = List[Int]()
    for i in range(len(points)):
        var at = len(left)
        while at and points[left[at - 1]].end > points[i].end:
            at -= 1
        if at and points[left[at - 1]].end == points[i].end:  # of two with one end, the one that reaches back further does for both
            if points[i].first < points[left[at - 1]].first:
                left[at - 1] = i
            continue
        left.insert(at, i)
    if len(left) <= most:
        return left^
    var chosen = List[Int]()

    def choose(place: Int) {mut chosen, imm} -> Int:
        """The one that leads closest to `place`."""
        var best = -1
        var most = 0
        for i in left:
            var at = points[i].back_to(place, window)
            if at > most or (at == most and best >= 0 and i in chosen):
                best = i
                most = at
        if best >= 0 and best not in chosen and len(chosen) < FEW:
            chosen.append(best)
        return best

    _ = choose(len(k.tokens))
    var last = choose(max(k.asked - TAIL, 0))
    _ = choose(k.asked)
    if choose(k.began) == last:  # it was asked twice, or comes from the SSD, and nobody knows where it began
        for i in range(1, len(left)):
            if left[i] == last and left[i - 1] not in chosen:
                chosen.append(left[i - 1])
    for place in parts:
        _ = choose(place)
    while len(left) > most:
        var closest = -1
        var least = Int.max
        for i in range(len(left)):
            var room = points[left[min(i + 1, len(left) - 1)]].end - (points[left[i - 1]].end if i else 0)
            if left[i] not in chosen and room < least:
                closest = i
                least = room
        _ = left.pop(closest)
    return left^


struct Found(Copyable, Movable):
    """Where the beginning of a question is: so many tokens, in the conversation `kept` (-1: the one in VRAM), with its return point
    `point` (-1: none is needed)."""

    var tokens: Int
    var kept: Int
    var point: Int

    def __init__(out self, tokens: Int, kept: Int, point: Int):
        self.tokens = tokens
        self.kept = kept
        self.point = point


struct Now[Saved: Copyable & Deinitable](Copyable, Movable):
    """The conversation in VRAM."""

    # The model
    var partly: Bool  # whether some layers do not remember everything
    var fixed: Bool  # those have a fixed size
    var window: Int  # or see so many tokens
    var circle: Int  # and have room for so many
    # The conversation
    var held: List[Int]  # the tokens whose keys and values are there, from position 0 on
    var oldest: Int  # the first position that the layers with a window still have; those of a fixed size are at this one
    var asked: Int  # where the last question ended
    var began: Int  # and what had to be read for it began
    var shared: Int  # where this conversation parts from another one, if that needs a return point; else 0
    var wishes: List[Int]  # positions worth going back to
    var points: List[Point[Self.Saved]]  # its return points

    def __init__(out self, *, partly: Bool, fixed: Bool, window: Int, circle: Int):
        self.partly = partly
        self.fixed = fixed
        self.window = window
        self.circle = circle
        self.held = List[Int]()
        self.oldest = 0
        self.asked = 0
        self.began = 0
        self.shared = 0
        self.wishes = List[Int]()
        self.points = List[Point[Self.Saved]]()

    def clear(mut self):
        self.held.clear()
        self.points.clear()
        self.wishes.clear()
        self.oldest = 0
        self.asked = 0
        self.began = 0
        self.shared = 0

    # Return points

    def can_return_to(self, position: Int) -> Bool:
        """With what is in VRAM."""
        return max(position - self.window, 0) >= self.oldest or not self.partly

    def reaching(self, position: Int) -> Int:
        """Where a return point for `position` begins, as far as VRAM still has it."""
        return max(position - self.window - OVERLAP, self.oldest, 0)

    def last_points(self) -> List[Tuple[Int, Int]]:
        """What to save of the layers with a window, or of a fixed size, so that this conversation can go on later: from where, to where."""
        var out = List[Tuple[Int, Int]]()
        if not self.partly:
            return out^
        var n = len(self.held)
        var first = self.reaching(self.asked if self.asked <= n and self.can_return_to(self.asked) else n)
        var place = self.shared if self.shared <= n and self.can_return_to(self.shared) else 0
        for p in self.points:
            if p.back_to(place, self.window) == place:
                place = 0
        if place and not self.fixed and place < first + self.window:
            out.append((self.reaching(place), place))
        out.append((first, n))
        return out^

    def next_goes_back_to(self) -> Int:
        """The return point that the next question needs, which begins shortly before the end of the last one; or -1, if `last_points` has
        that place, or if the question has not been read yet."""
        var place = max(self.asked - TAIL, 0)
        var needed = -1
        if self.asked > len(self.held) or self.can_return_to(place):
            return needed
        var best = 0
        for i in range(len(self.points)):
            var at = self.points[i].back_to(place, self.window)
            if at > best:
                best = at
                needed = i
        return needed

    def closest_point(self, but: Int = -1) -> Int:
        """The one that is missed least: without it, its neighbours are not far apart. Not the one with the number `but`; -1 if there is no
        other."""
        var closest = -1
        var least = Int.max
        for i in range(len(self.points)):
            if i == but:
                continue
            var before = self.points[i - 1].end if i else 0
            var after = self.points[min(i + 1, len(self.points) - 1)].end
            if after - before < least:
                closest = i
                least = after - before
        return closest

    # A new question

    def find(self, kept: List[Kept[Self.Saved]], ids: List[Int]) -> Found:
        """How many tokens at the beginning of `ids` need no reading, and where they are."""
        var best = Found(0, -1, -1)
        var most = len(ids) - 1  # the last token is always read, as it gives the next one

        def look(tokens: List[Int], points: List[Point[Self.Saved]], number: Int, in_vram: Bool) {mut best, imm}:
            var same = min(common(tokens, ids), most)
            if same > best.tokens and (not self.partly or (in_vram and self.can_return_to(same))):
                best = Found(same, number, -1)
            for p in range(len(points)):
                var at = points[p].back_to(same, self.window)
                if at > best.tokens:
                    best = Found(at, number, p)

        look(self.held, self.points, -1, True)
        for i in range(len(kept) - 1, -1, -1):  # from the last used on
            look(kept[i].tokens, kept[i].points, i, False)
        return best^

    def is_worth_keeping(self, same: Int) -> Bool:
        """Whether this conversation should go to RAM when a question comes that shares only its first `same` tokens."""
        return len(self.held) - same >= LEAST and not is_earlier_state(self.asked, len(self.held), same)

    def ask(mut self, length: Int, at: Int, known: Int, came_back: Bool, tail: Int):
        """A question of `length` tokens goes on at `at`. `known`: so many have been read before, whether there is a way back or not.
        `came_back`: the conversation was not in VRAM before."""
        if known >= at + LEAST:
            self.shared = min(known, length - tail)
        else:  # the next question may write the last one's end differently: then a little before that is right
            self.shared = 0 if came_back else min(self.shared, at)
        if length != self.asked or at < self.began:  # else the same question comes once more
            self.began = at
        self.asked = length

    # While the engine reads and writes

    def wish(mut self, position: Int):
        """`position` is one that a later question may go back to."""
        if position not in self.wishes:
            self.wishes.append(position)

    def overwrite(mut self, start: Int, end: Int) raises -> List[Tuple[Int, Int]]:
        """The positions from `start` to `end` will be written. Returns what must be saved before, as it is lost then: from where, to where."""
        if self.fixed and start != 0 and start != self.oldest:
            raise Error("the model's memory is at token ", self.oldest, " and cannot go on from ", start)
        if start == 0:
            self.oldest = 0
        if len(self.held) > start:
            self.held.shrink(start)
        var points = List[Point[Self.Saved]]()
        for p in self.points:
            if start and p.back_to(start, self.window) >= 0:
                points.append(Point[Self.Saved](p.first, min(p.end, start), p.saved.copy(), p.number))
        self.points = points^
        var oldest = max(self.oldest, end - self.circle) if self.partly else 0
        var lost = List[Tuple[Int, Int]]()
        var wishes = List[Int]()
        sort(self.wishes)
        for p in self.wishes:
            if p > start:
                continue
            if max(p - self.window - OVERLAP, 0) >= oldest:
                wishes.append(p)
            elif p and self.can_return_to(p):
                lost.append((self.reaching(p), p))
        self.wishes = wishes^
        self.oldest = oldest
        return lost^
