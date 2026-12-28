"""What the engine is told when it starts."""

from std.sys import argv

comptime KNOWN = ["data", "prepared", "measure", "length", "vram", "keep", "disk", "spec"]  # format/shared.json


struct Arguments(Movable):
    var path: String
    var names: List[String]
    var values: List[String]

    def __init__(out self) raises:
        self.path = String(argv()[1]) if len(argv()) > 1 else String()
        self.names = List[String]()
        self.values = List[String]()
        for i in range(2, len(argv()), 2):
            var name = String(argv()[i].removeprefix("--"))
            if name not in materialize[KNOWN]() or i + 1 >= len(argv()):
                raise Error(argv()[i], " is not known, or has no value after it")
            self.names.append(name)
            self.values.append(String(argv()[i + 1]))

    def text(self, name: String, default: String) -> String:
        for i in range(len(self.names)):
            if self.names[i] == name:
                return self.values[i]
        return default

    def number(self, name: String, default: Int) raises -> Int:
        return atol(self.text(name, String(default)))
