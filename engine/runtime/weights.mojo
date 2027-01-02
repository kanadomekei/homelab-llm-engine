"""Many blocks of weights at once, from a form that GGUF files have to what our GPU operations read, or to plain numbers. What a single block
is made of, each form says itself (shared/forms/)."""

from shared.forms import BlocksOf, Blocks, KINDS


def pack(kind: Int, source: Int, blocks: Int, to: Int, first: Int, all: Int) -> Bool:
    """Puts blocks first, first + 1, ... of a matrix with `all` of them where they belong: all weights come first, then all scales.

    False if a scale does not fit, or if the form is not known.
    """
    comptime for i in range(KINDS):
        comptime B = BlocksOf[i]
        if kind == B.GGUF:
            comptime WEIGHTS = B.WEIGHTS * B.Packed.BITS // 8  # bytes of a block's weights and of its scales
            comptime SCALES = B.WEIGHTS // 16
            var good = True
            for n in range(blocks):
                good &= B.pack(source + B.BYTES * n, to + WEIGHTS * (first + n), to + WEIGHTS * all + SCALES * (first + n))
            return good
    return False


def unpack(kind: Int, source: Int, blocks: Int, to: Int, by: Float32) raises:
    """One row of a matrix as float32, multiplied by `by`."""
    var out = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=to)
    comptime for i in range(KINDS):
        comptime B = BlocksOf[i]
        if kind == B.GGUF:
            for n in range(blocks):
                B.numbers(source + B.BYTES * n, out.unsafe_offset(B.WEIGHTS * n), by)
            return
    raise Error("weights of GGUF type ", kind, " cannot be read as numbers")
