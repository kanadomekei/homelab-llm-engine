"""The layers' memories of the conversation in VRAM, and moving parts of them to RAM and back. What they are, and how many bytes, says plan/shapes.mojo."""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from base.system import Writer
from plan.shapes import Shapes

comptime Here = DeviceBuffer[DType.uint8]
comptime There = HostBuffer[DType.uint8]


struct Layers(Movable):
    var gpu: DeviceContext[]
    var memory: List[Here]
    var shapes: Shapes
    var before: List[Here]  # those of a fixed size as they were at `mark`

    def __init__(out self, gpu: DeviceContext[], var memory: List[Here], var shapes: Shapes):
        self.gpu = gpu
        self.memory = memory^
        self.shapes = shapes^
        self.before = List[Here]()

    # Between VRAM and RAM

    def copy(self, l: Int, first: Int, end: Int, host: There, skip: Int = 0, back: Bool = False) raises:
        """Layer l's positions from `first` to `end`, to or from `host`'s positions from `skip` on. `synchronize` before `host` goes."""
        if self.shapes.about[l].fixed():
            if back:
                self.memory[l].enqueue_copy_from(host)
            else:
                host.enqueue_copy_from(self.memory[l])
            return
        var row = self.shapes.about[l].row()
        var positions = self.shapes.about[l].positions()
        var there = len(host) // (2 * row)
        var begin = self.shapes.begin(l, first, end)
        var now = begin
        while now < end:
            var at = now % positions
            var n = min(end - now, positions - at)
            for i in range(2):  # keys, values
                var a = self.memory[l].create_sub_buffer[DType.uint8]((i * positions + at) * row, n * row)
                var b = host.create_sub_buffer[DType.uint8]((i * there + skip + now - begin) * row, n * row)
                if back:
                    a.enqueue_copy_from(b)
                else:
                    b.enqueue_copy_from(a)
            now += n

    def saved(self, layers: List[Int], first: Int, end: Int) raises -> List[There]:
        """New buffers in RAM with these layers' positions, which are still on their way."""
        var out = List[There]()
        for l in layers:
            out.append(self.gpu.enqueue_create_host_buffer[DType.uint8](self.shapes.bytes(l, first, end)))
            self.copy(l, first, end, out[len(out) - 1])
        return out^

    def write(self, mut w: Writer, l: Int, first: Int, end: Int, host: There) raises:
        """Layer l's positions from `first` to `end` to a file. `host` begins at `first`, and may know more than up to `end`: a point is cut
        short when the conversation goes on in another way."""
        if self.shapes.about[l].fixed():
            w.write(host.as_span())
            return
        var row = self.shapes.about[l].row()
        for i in range(2):  # keys, values
            var begin = i * (len(host) // 2)
            w.write(host.as_span()[begin : begin + (end - self.shapes.begin(l, first, end)) * row])

    # Trying something, for layers of a fixed size: the others need only be overwritten

    def mark(mut self) raises:
        """Notes the fixed ones as they are, in VRAM."""
        if not self.shapes.fixed:
            return
        if len(self.before) == 0:
            for l in self.shapes.still:
                self.before.append(self.gpu.enqueue_create_buffer[DType.uint8](self.shapes.about[l].size()))
        for i in range(len(self.shapes.still)):
            self.before[i].enqueue_copy_from(self.memory[self.shapes.still[i]])

    def back_to_mark(self) raises:
        for i in range(len(self.before)):
            self.memory[self.shapes.still[i]].enqueue_copy_from(self.before[i])


def size(buffers: List[There]) -> Int:
    var out = 0
    for b in buffers:
        out += len(b)
    return out
