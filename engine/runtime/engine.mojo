"""Runs a prepared model: one conversation at a time. The experts have files of their own (experts.mojo, kernels/experts/)."""

from max.gpu.host import DeviceBuffer

from base.system import *
from device import CONTEXT, Gpu, SPARE
from memory.conversations import Conversations
from memory.disk import Disk
from memory.layers import Here, Layers
from plan.budget import experts_that_fit, for_max, ram_limit, without_experts
from plan.shapes import Shapes
from runtime.experts import Experts
from runtime.max_c import BF16, F32, FP8, Lent, allow
from runtime.prepared import Prepared
from runtime.runner import Runner, TRIED
from runtime.usage import bring_most_used, save_usage
from runtime.words import Words


struct Settings(Copyable, Movable):
    """What can be chosen when an engine starts."""

    var length: Int  # tokens a conversation can have
    var vram: Int  # the most bytes to use; 0 for what is free
    var keep: Int  # bytes of RAM for other conversations; -1 for what the PC can spare, 0 for none, on the SSD neither
    var slots: Int  # experts of each layer in VRAM; 0 for as many as fit
    var saved: String  # the folder where conversations stay when the engine ends; "" for nowhere
    var drafts: Bool  # whether several tokens are tried at once (front/drafts.mojo)
    var empty: Bool  # no experts are read: only to measure
    var chunk: Int  # the most tokens read at once, but see `Prepared.set_chunk`; 0 for as many as the graph can

    def __init__(out self, length: Int = 32768, *, vram: Int = 0, keep: Int = -1, slots: Int = 0, var saved: String = "", drafts: Bool = True, empty: Bool = False, chunk: Int = 0):
        self.length = length
        self.vram = vram
        self.keep = keep
        self.slots = slots
        self.saved = saved^
        self.drafts = drafts
        self.empty = empty
        self.chunk = chunk


struct Engine(Movable):
    """Mojo gives the fields back in the order in which they stand here. So `runner` must stay before `experts`, `one` and `past`: MAX and its
    recorded steps were only lent that memory."""

    var about: Prepared
    var length: Int  # tokens a conversation can have
    var runner: Runner
    var words: Words
    var experts: Experts
    var one: DeviceBuffer[DType.float32]
    var past: Conversations
    var drafts: Bool  # whether several tokens are tried at once
    var ready: Int  # experts that were in VRAM before the first question
    var keeps_what_it_can: Bool  # nobody has said how much RAM other conversations may take

    def __init__(out self, var about: Prepared, how: Settings) raises:
        if about.gpu != Gpu().kind():
            raise Error("the model was prepared for another GPU, ", about.gpu, ": prepare it again")
        about.set_length(how.length)
        if how.chunk and not about.set_chunk(how.chunk):
            print(t"--chunk {how.chunk} is too little to plan the GPU's memory with: {about.chunk} tokens are read at once", flush=True)
        self.length = how.length
        self.drafts = how.drafts
        self.ready = 0
        var slots = min(how.slots, about.experts)
        if not slots and not how.empty:  # who measures has said already how much MAX may take
            if not about.working:
                raise Error("what the model needs of the GPU's memory was not measured: prepare it again")
            var fixed = without_experts(about.memories, about.weight_bytes, drafts=self.drafts, step=about.chunk * about.working)
            slots = experts_that_fit(how.vram if how.vram else Gpu().free() - SPARE, CONTEXT, fixed, about.slot_bytes(), about.experts)
            allow(for_max(fixed, slots, about.slot_bytes()))
        var runner = Runner(about)
        var gpu = runner.gpu

        # What stays in VRAM: the conversation's memory, the cache's state and the slots
        var memory = List[Here]()
        for m in about.memories:
            memory.append(gpu.enqueue_create_buffer[DType.uint8](m.size()))
            memory[len(memory) - 1].enqueue_fill(0)
            var dtype = F32 if m.fixed() else (FP8 if m.bytes == 1 else BF16)
            runner.staying[String("memory.", len(memory) - 1)] = Lent(Int(memory[len(memory) - 1].unsafe_ptr()), m.shape.copy(), dtype)
        self.experts = Experts(gpu, about, slots, empty=how.empty)
        runner.staying["cache"] = self.experts.lent_state()
        self.one = gpu.enqueue_create_buffer[DType.float32](1)
        self.one.enqueue_fill(1)
        runner.staying["one"] = Lent(Int(self.one.unsafe_ptr()), [1, 1], F32)
        self.experts.lend(about, runner.staying)
        self.runner = runner^
        gpu.synchronize()
        var t = seconds()
        if not how.empty:
            self.experts.read(about)
        self.words = Words(about)
        print(t"experts loaded in {tenths(seconds() - t)} s")
        var layers = Layers(gpu, memory^, Shapes(about.memories.copy(), about.window))
        self.keeps_what_it_can = how.keep < 0
        var keep = ram_limit(0, 0, available_ram(), layers.shapes.one_point(), layers.shapes.fixed) if self.keeps_what_it_can else how.keep
        self.past = Conversations(layers^, keep, Disk(how.saved if how.keep else "", about.identity))
        self.about = about^

    def look_for_ram(mut self) -> Bool:
        """Whether other conversations may take more RAM from now on: the PC may have been short of it when the engine started."""
        if not self.keeps_what_it_can:
            return False
        ref shapes = self.past.vram.layers.shapes
        return self.past.grow(ram_limit(self.past.ram.limit, self.past.used(), available_ram(), shapes.one_point(), shapes.fixed))

    # One step

    def step(mut self, ids: Span[Int, _], start: Int, logits: Bool = True, each: Bool = False) raises:
        """Reads these tokens, the first of which is at position `start`. Then `runner` says what comes next, with `each`
        after every one of them."""
        if len(ids) == 0 or len(ids) > self.about.chunk or start + len(ids) > self.length:
            raise Error("so many tokens cannot be read at position ", start)
        for id in ids:
            if not 0 <= id < self.about.vocab:
                raise Error("there is no token ", id)
        self.past.overwrite(start, start + len(ids))
        self.words.look_up(ids, self.past.held(), start, self.runner.row_address())
        self.runner.step(len(ids), start, logits, each)
        self.past.written(ids, start)

    # Trying tokens that may turn out wrong

    def try_out(mut self, ids: Span[Int, _], start: Int, logits: Bool) raises:
        """Reads `TRIED` tokens of which only the first is certain. `runner` says what comes after each."""
        self.past.mark()
        self.step(ids, start, logits, each=True)

    def take_back(mut self, ids: Span[Int, _], start: Int, right: Int, go_on: Bool) raises:
        """After `try_out`: of these tokens only the first `right` were right. `go_on`: more will be read after them."""
        var again = self.past.take_back(right)
        if not go_on:
            return
        var at = 0
        while at < again:  # in sizes that are recorded
            var n = 2 if again - at >= 2 else 1
            self.step(ids[at : at + n], start + at, False)
            at += n

    def draft_cost(self) -> Float64:
        """How many single tokens could be read in the time that `try_out` takes, with what `take_back` does then, where most drafts are
        right. With higher numbers, or with those of the clock, copying a program was slower (docs/log/zero-base.md)."""
        return 1.5 if self.past.can_undo_for_free() else 2.0

    def warm_up(mut self) raises:
        """Reads once as much as it can, and then what every answer needs: the largest first, so that MAX has its room before it records a step.
        The other sizes that are recorded (`RECORDED` in runner.mojo) are when they first come."""
        var nothing = List[Int](length=min(self.about.chunk, self.length), fill=0)
        self.step(nothing, 0)
        self.step(Span(nothing)[:1], 0)
        if self.drafts:
            self.step(Span(nothing)[:TRIED], 0)
        self.past.forget()
        self.ready = bring_most_used(self.experts, self.about, self.past.disk.folder)

    def save_usage(self):
        """For the next start."""
        try:
            save_usage(self.experts, self.about, self.past.disk.folder)
        except problem:
            print("which experts were used most could not be saved:", problem, flush=True)
