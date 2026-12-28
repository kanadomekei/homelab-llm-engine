"""What a token is before the first layer: its row of the word table, which stays in RAM, and what a model wants beside it (pairs.mojo)."""

from base.system import File, NUMBER, Room
from runtime.pairs import PairRows
from runtime.prepared import Prepared, Tensor
from runtime.weights import unpack


struct Words(Movable):
    var table: Tensor
    var scale: Float32
    var rows: Room
    var width: Int  # numbers for each token
    var beside: Optional[PairRows]
    var dim: Int  # where those begin

    def __init__(out self, about: Prepared) raises:
        self.table = about.words.copy()
        self.scale = about.words_scale
        self.width = about.row_width()
        self.dim = about.dim
        var bytes = self.table.rows * self.table.row_bytes()
        self.rows = Room(bytes)
        if not File(about.paths[self.table.file]).read(self.rows.address, bytes, self.table.place):
            raise Error("cannot read the word table")
        self.beside = None
        if about.pairs:
            self.beside = PairRows(about.pairs.value().copy(), about.paths)

    def look_up(self, ids: Span[Int, _], held: List[Int], start: Int, to: Int) raises:
        """Writes the rows of these tokens to the address `to`. `held`: the tokens before position `start`."""
        for i in range(len(ids)):
            unpack(self.table.kind, self.rows.address + ids[i] * self.table.row_bytes(), self.table.row_blocks(), to + i * self.width * NUMBER, self.scale)
        if self.beside:
            self.beside.value().look_up(ids, held, start, to + self.dim * NUMBER, self.width * NUMBER)
