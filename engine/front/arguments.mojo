"""What the engine is told when it starts."""

from std.sys import argv

from shared.agreed import ENGINE_SETTINGS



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
            if name not in materialize[ENGINE_SETTINGS]() or i + 1 >= len(argv()):
                raise Error(argv()[i], " is not known, or has no value after it")
            self.names.append(name)
            self.values.append(String(argv()[i + 1]))

    def text(self, name: String, default: String) -> String:
        for i in range(len(self.names)):
            if self.names[i] == name:
                return self.values[i]
        return default

    def number(self, name: String, default: Int, least: Int = 0) raises -> Int:
        var text = self.text(name, String(default))
        try:
            var n = atol(text)
            if n >= least:
                return n
        except:
            pass
        raise Error("--", name, " needs a whole number from ", least, " on, not \"", text, "\"")

    def is_on(self, name: String, default: String) raises -> Bool:
        var text = self.text(name, default)
        if text not in ["on", "off"]:
            raise Error("--", name, " needs on or off, not \"", text, "\"")
        return text == "on"
