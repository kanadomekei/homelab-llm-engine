"""Picks the next token from the logits: the likeliest, or one by chance, the likelier the oftener.

Most of this only reads the logits. What writes to them says so by asking for a span that can be written to."""

from std.math import exp, isnan, log
from std.time import perf_counter_ns

comptime WIDE = 16  # numbers looked at together
comptime STEPS = 1024  # that `nearest` tells apart
comptime NO_TOKEN_FITS = -1


def highest(logits: Span[Float32, _]) raises -> Float32:
    """All ways to pick a token begin here, so this is where it is noticed if the model is broken. Else any token would do as well."""
    var bad = SIMD[DType.bool, WIDE](fill=False)
    var best = SIMD[DType.float32, WIDE](Float32.min)
    var p = logits.unsafe_ptr()
    var whole = len(logits) // WIDE * WIDE
    for i in range(0, whole, WIDE):
        var some = p.unsafe_load[width=WIDE](i)
        bad |= isnan(some)
        best = max(best, some)
    var out = best.reduce_max()
    var broken = bad.reduce_or()
    for i in range(whole, len(logits)):
        broken |= isnan(logits[i])
        out = max(out, logits[i])
    if broken:
        raise Error("the model has computed something that is no number (NaN): its file, or the GPU's memory, may be damaged")
    return out


def above(logits: Span[Float32, _], least: Float32) -> List[Int]:
    """All tokens with more than `least`, in their order."""
    var out = List[Int]()
    var p = logits.unsafe_ptr()
    var whole = len(logits) // WIDE * WIDE
    for i in range(0, whole, WIDE):
        if p.unsafe_load[width=WIDE](i).reduce_max() > least:  # nearly never
            for k in range(i, i + WIDE):
                if logits[k] > least:
                    out.append(k)
    for i in range(whole, len(logits)):
        if logits[i] > least:
            out.append(i)
    return out^


def in_order(logits: Span[Float32, _], var tokens: List[Int], most: Int) -> List[Int]:
    """The `most` likeliest of these tokens, the likeliest first; the lower number first if two are the same."""

    def before(a: Int, b: Int) {imm} -> Bool:
        return logits[a] > logits[b] or (logits[a] == logits[b] and a < b)

    sort(tokens, before)
    if len(tokens) > most:
        tokens.shrink(most)
    return tokens^


def nearest(logits: Span[Float32, _], tokens: List[Int], best: Float32, depth: Float32, n: Int) -> List[Int]:
    """Of these tokens, none of which is more than `depth` below `best`, the `n` likeliest and few others: counted, not sorted."""
    var steps = List[Int](length=STEPS + 1, fill=0)

    def step(token: Int) {imm} -> Int:
        return min(Int((best - logits[token]) * (STEPS / depth)), STEPS)

    for token in tokens:
        steps[step(token)] += 1
    var last = 0
    var found = steps[0]
    while found < n and last < STEPS:
        last += 1
        found += steps[last]
    return [token for token in tokens if step(token) <= last]


def likeliest(logits: Span[Float32, _], n: Int) raises -> List[Int]:
    """The `n` likeliest tokens, the likeliest first."""
    var best = highest(logits)
    for depth in [1, 2, 4, 6, 8, 12, 16, 32, 1024]:  # sorting them all would take longer than the GPU's work for a token
        var near = above(logits, best - Float32(depth))
        if len(near) >= n:
            if len(near) > 4 * n:  # between two depths there can be nearly all
                near = nearest(logits, near, best, Float32(depth), n)
            return in_order(logits, near^, n)
    var all = List[Int](capacity=len(logits))
    for i in range(len(logits)):
        all.append(i)
    return in_order(logits, all^, n)


def the_likeliest(logits: Span[Float32, _]) raises -> Int:
    var best = highest(logits)
    for i in range(len(logits)):
        if logits[i] == best:
            return i
    return 0


struct RandomNumbers(Movable):
    """One answer has its own, so that it does not change another's (SplitMix64)."""

    var state: UInt64

    def __init__(out self, start: Int):
        self.state = UInt64(start) if start >= 0 else UInt64(perf_counter_ns())

    def next(mut self) -> Float64:
        """From 0 up to, but never, 1."""
        self.state += 0x9E3779B97F4A7C15
        var x = self.state
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB
        return Float64((x ^ (x >> 31)) >> 11) / Float64(1 << 53)


struct Picker(Movable):
    """The lower the temperature, the likelier the likeliest. Of the others only these stay: the `top_k` likeliest (0: all), as many as
    together reach `top_p`, and those at least `min_p` times as likely as the likeliest."""

    var chance: Bool  # False: always the likeliest
    var temperature: Float64
    var top_k: Int
    var top_p: Float64
    var min_p: Float64
    var random: RandomNumbers

    def __init__(out self, temperature: Float64 = 0, top_k: Int = 0, top_p: Float64 = 1, min_p: Float64 = 0, start: Int = -1):
        """`start`: the same number gives the same answer again; -1 for a new one each time."""
        self.chance = temperature > 0 and top_p > 0 and top_k != 1
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.min_p = min_p
        self.random = RandomNumbers(start)

    def pick(mut self, logits: Span[Float32, _]) raises -> Int:
        if not self.chance:
            return the_likeliest(logits)
        var best = highest(logits)
        var least = max(log(self.min_p) if self.min_p > 0 else -20.0, -20.0)  # e**-20: all of them together would not matter
        var floor = best + Float32(least * self.temperature)
        if not self.top_k and self.top_p >= 1:
            return self.any_above(logits, best, floor)
        var all = 0.0 if self.top_k else self.shares(logits, best, floor, 0, len(logits))
        var near = List[Int]()
        for depth in [-1.5, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0, -10.0, -12.0, least]:  # a look costs less than sorting too many
            near = above(logits, best + Float32(max(depth, least) * self.temperature))
            if self.top_k and len(near) >= self.top_k:
                break
            if not self.top_k:
                var found = 0.0
                for t in near:
                    found += exp(Float64(logits[t] - best) / self.temperature)
                if found >= self.top_p * all:
                    break
        if len(near) == 0:
            return the_likeliest(logits)
        near = in_order(logits, near^, self.top_k if self.top_k else len(near))
        var reached = List[Float64](capacity=len(near))
        var sum = 0.0
        for t in near:
            sum += exp(Float64(logits[t] - best) / self.temperature)
            reached.append(sum)
        var n = len(near)
        if self.top_p < 1:
            var enough = self.top_p * (sum if self.top_k else all)
            n = 0
            while n < len(near) - 1 and reached[n] < enough:
                n += 1
            n += 1
        var x = self.random.next() * reached[n - 1]
        for i in range(n):
            if reached[i] > x:
                return near[i]
        return near[n - 1]

    def pick_fitting[o: MutOrigin](mut self, logits: Span[Float32, o], fits: Some[def(Int) -> Bool]) raises -> Int:
        """One of the tokens that fit, or NO_TOKEN_FITS. `logits` are changed."""
        for n in [16, 1024, len(logits)]:  # nearly always one of the first few fits
            var fitting = List[Int]()
            for token in likeliest(logits, n):
                if fits(token):
                    fitting.append(token)
                    if not self.chance:
                        break
            if len(fitting):
                return self.among(logits, fitting)
        return NO_TOKEN_FITS

    def among[o: MutOrigin](mut self, logits: Span[Float32, o], tokens: List[Int]) raises -> Int:
        """One of these tokens, the likeliest of which comes first. The others' logits are lost."""
        if not self.chance or len(tokens) == 1:
            return tokens[0]
        var kept = List[Float32]()
        for t in tokens:
            kept.append(logits[t])
        logits.fill(Float32.min)
        for i in range(len(tokens)):
            logits[tokens[i]] = kept[i]
        return self.pick(logits)

    def shares(self, logits: Span[Float32, _], best: Float32, floor: Float32, begin: Int, end: Int) -> Float64:
        """How likely the tokens above `floor` are together, as a multiple of the likeliest one."""
        comptime Wide = SIMD[DType.float32, WIDE]
        var p = logits.unsafe_ptr()
        var by = Float32(1 / self.temperature)
        var out = 0.0
        var i = begin
        while i + WIDE <= end:
            var x = p.unsafe_load[width=WIDE](i)
            out += Float64(x.gt(floor).select(exp((x - best) * by), Wide(0)).reduce_add())
            i += WIDE
        for k in range(i, end):
            if logits[k] > floor:
                out += Float64(exp((logits[k] - best) * by))
        return out

    def any_above(mut self, logits: Span[Float32, _], best: Float32, floor: Float32) raises -> Int:
        """One of all tokens above `floor`: first finds its part of the vocabulary, then the token there."""
        comptime PART = 1024
        var reached = List[Float64](capacity=len(logits) // PART + 1)
        var sum = 0.0
        for begin in range(0, len(logits), PART):
            sum += self.shares(logits, best, floor, begin, min(begin + PART, len(logits)))
            reached.append(sum)
        var x = self.random.next() * sum
        for part in range(len(reached)):
            if reached[part] > x:
                var at = reached[part - 1] if part else 0.0
                var last = -1
                for i in range(part * PART, min((part + 1) * PART, len(logits))):
                    if logits[i] > floor:
                        last = i
                        at += exp(Float64(logits[i] - best) / self.temperature)
                        if at > x:
                            return i
                if last >= 0:
                    return last
        return the_likeliest(logits)
