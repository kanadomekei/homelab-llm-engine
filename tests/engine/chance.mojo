"""What several checks need: numbers by chance, which are the same every time, and a line for each result."""


struct Chance(Movable):
    var at: UInt64

    def __init__(out self, seed: Int):
        self.at = UInt64(seed) * 0x9E3779B97F4A7C15 + 1

    def below(mut self, n: Int) -> Int:
        self.at = self.at * 6364136223846793005 + 1442695040888963407
        return Int((self.at >> 33) % UInt64(n))


def say(good: Bool, what: String) -> Bool:
    print("OK  " if good else "FAIL", what)
    return good
