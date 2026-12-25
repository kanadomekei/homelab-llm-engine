"""Runs what export.py saved, without Python, and compares every number with Python's. Usage: run_saved SLOTS, as in try.sh."""

from max_c import *
from std.sys import argv
from std.ffi import external_call
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext, HostBuffer

comptime LAYERS = 6
comptime READ = 32
comptime STEPS = 200
comptime DIM = 2880
comptime VOCAB = 201088
comptime BF = Int32(80)
comptime U8 = Int32(134)
comptime U32 = Int32(138)
comptime I32 = Int32(139)
comptime I64 = Int32(141)

def read(path: String, into: Int, size: Int, at: Int = 0) raises:
    var z = zero(path)
    var mode = zero("rb")
    var f = external_call["fopen", Int](Int(z.unsafe_ptr()), Int(mode.unsafe_ptr()))
    _ = z^
    _ = mode^
    _ = external_call["fseeko", Int32](f, at, Int32(0))
    var got = external_call["fread", Int](into, 1, size, f)
    _ = external_call["fclose", Int32](f)
    if got != size:
        raise Error("could not read ", path)

def size_of(path: String) raises -> Int:
    with open(path, "r") as f:
        return Int(f.seek(0, 2))

def f32(at: Int, i: Int) -> Float32:
    return Pointer[Float32, ImmUntrackedOrigin](unsafe_from_address=at + 4 * i)[]

def median(var t: List[Float64]) -> Float64:
    sort(t)
    return t[len(t) // 2]

def main() raises:
    var SLOTS = atol(argv()[1])
    var t0 = perf_counter_ns()
    var m = Max(GPU)
    var ctx = DeviceContext()
    # the weights, named in weights.txt
    var weights: List[UInt8]
    var names = List[List[UInt8]]()
    var offsets = List[Int]()
    with open("/out/weights.txt", "r") as f:
        for line in f.read().split("\n"):
            var parts = line.split(" ")
            if len(parts) == 2:
                names.append(zero(String(parts[0])))
                offsets.append(Int(String(parts[1])))
    var size = size_of("/out/weights.bin")
    weights = List[UInt8](length=size, fill=0)
    var base = Int(weights.unsafe_ptr())
    read("/out/weights.bin", base, size)
    var name_at = List[Int]()
    var data_at = List[Int]()
    for i in range(len(names)):
        name_at.append(Int(names[i].unsafe_ptr()))
        data_at.append(base + offsets[i])
    var registry = m.lib.call["M_newWeightsRegistry", Int](Int(name_at.unsafe_ptr()), Int(data_at.unsafe_ptr()), len(names), m.status)
    _ = name_at^
    _ = data_at^
    m.check("registry")
    var model = m.open("/out/gpt.mef", registry)
    print("graph and weights ready", Float64(perf_counter_ns() - t0) / 1e9, "s")

    # what stays: memories, state, experts
    var keep = m.lib.call["M_newAsyncTensorMap", Int](m.ctx)
    var zeros = List[UInt8](length=SLOTS * 5760 * 1620, fill=0)
    var one: List[Float32] = [1]
    var hosts = List[HostBuffer[DType.uint8]]()
    var shapes = List[List[Int64]]()
    var kinds = List[Int32]()
    for _ in range(3):
        shapes.append([])
        kinds.append(F32)
    for l in range(LAYERS):
        shapes.append([Int64(2), Int64(192 if l % 2 == 0 else 1024), 8, 64])
        kinds.append(BF)
    shapes.append([LAYERS, 1544])
    kinds.append(I32)
    shapes.append([1, 1])
    kinds.append(F32)
    var at = 0
    for l in range(LAYERS):
        for host in range(2):
            for part in range(2):
                var rows = 5760 if part == 0 else 2880
                shapes.append([Int64(32 if host else SLOTS), Int64(rows), 1620])
                kinds.append(U8)
                if host:
                    var n = 32 * rows * 1620
                    var b = ctx.enqueue_create_host_buffer[DType.uint8](n)
                    read("/out/experts.bin", Int(b.unsafe_ptr()), n, at)
                    at += n
                    hosts.append(b^)
    var where_ = List[Int]()  # the address of each input that stays
    for i in range(len(shapes)):
        if i < 3:
            where_.append(0)
            continue
        var on_host = i >= 11 and (i - 11) % 4 >= 2
        var name = String("input", i)
        if on_host:
            where_.append(Int(hosts[(i - 11) // 4 * 2 + (i - 11) % 4 - 2].unsafe_ptr()))
        else:
            m.lend(keep, name, Int(one.unsafe_ptr()) if i == 10 else Int(zeros.unsafe_ptr()), shapes[i].copy(), kinds[i])
            where_.append(m.lib.call["M_getTensorData", Int](m.of(keep, name)))
    print("experts ready", Float64(perf_counter_ns() - t0) / 1e9, "s")

    var rows = List[Float32](length=(READ + STEPS) * DIM, fill=0)
    read("/out/rows.bin", Int(rows.unsafe_ptr()), len(rows) * 4)
    var right = List[Float32](length=(STEPS + 1) * VOCAB, fill=0)
    read("/out/python.bin", Int(right.unsafe_ptr()), len(right) * 4)

    def inputs(n: Int, rows_at: Int, ends_at: Int, start_at: Int) raises {imm} -> Int:
        var map = m.lib.call["M_newAsyncTensorMap", Int](m.ctx)
        m.lend(map, "input0", rows_at, [Int64(n), DIM], F32)
        m.lend(map, "input1", ends_at, [Int64(2)], U32)
        m.lend(map, "input2", start_at, [Int64(1)], I64)
        for i in range(3, len(shapes)):
            m.lend(map, String("input", i), where_[i], shapes[i].copy(), kinds[i], on_host=i >= 11 and (i - 11) % 4 >= 2)
        return map

    def compare(logits: Int, step: Int) raises {imm} -> Int:
        """How many of a step's numbers differ from Python's."""
        var here = m.lib.call["M_copyTensorToDevice", Int](logits, m.host, m.status)
        m.check("copy")
        var p = m.lib.call["M_getTensorData", Int](here)
        var wrong = 0
        for i in range(VOCAB):
            wrong += Int(f32(p, i) != right[step * VOCAB + i])
        m.lib.call["M_freeTensor"](here)
        return wrong

    def token(t: Int) raises {imm} -> Int64:
        var here = m.lib.call["M_copyTensorToDevice", Int](t, m.host, m.status)
        m.check("copy")
        var out = Pointer[Int64, ImmUntrackedOrigin](unsafe_from_address=m.lib.call["M_getTensorData", Int](here))[]
        m.lib.call["M_freeTensor"](here)
        return out

    # the prompt, many tokens at once
    var ends: List[UInt32] = [0, READ]
    var start: List[Int64] = [0]
    var map = inputs(READ, Int(rows.unsafe_ptr()), Int(ends.unsafe_ptr()), Int(start.unsafe_ptr()))
    var out = m.lib.call["M_executeModelSync", Int](m.ctx, model, map, m.status)
    m.check("execute")
    print("prompt:", compare(m.of(out, "output0"), 0), "of", VOCAB, "numbers differ from Python's")

    # single tokens: recorded once, then replayed, from addresses that never change
    var row_there = ctx.enqueue_create_buffer[DType.float32](DIM)
    var ends_there = ctx.enqueue_create_buffer[DType.uint32](2)
    var start_there = ctx.enqueue_create_buffer[DType.int64](1)
    ends[1] = 1
    ends_there.enqueue_copy_from(Span(ends))
    ctx.synchronize()
    var single = inputs(1, Int(row_there.unsafe_ptr()), Int(ends_there.unsafe_ptr()), Int(start_there.unsafe_ptr()))
    var given = List[Int]()
    for i in range(len(shapes)):
        given.append(m.of(single, String("input", i)))
    var key: List[UInt64] = [1]
    var count: List[Int] = [0]
    var outs = m.lib.call["M_captureModelSync", Int](m.ctx, model, Int(key.unsafe_ptr()), 1, Int(given.unsafe_ptr()), len(given), Int(count.unsafe_ptr()), m.status)
    m.check("capture")
    var logits = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=outs)[]
    var next = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=outs + 8)[]
    print("recorded,", count[0], "outputs")
    var times = List[Float64]()
    var own = List[Float64]()
    var wrong = 0
    for i in range(STEPS):
        var t = perf_counter_ns()
        start[0] = Int64(READ + i)
        row_there.enqueue_copy_from(Span(rows)[(READ + i) * DIM : (READ + i + 1) * DIM])
        start_there.enqueue_copy_from(Span(start))
        ctx.synchronize()
        var t1 = perf_counter_ns()
        m.lib.call["M_replayModelSync"](m.ctx, model, Int(key.unsafe_ptr()), 1, Int(given.unsafe_ptr()), len(given), m.status)
        own.append(Float64(perf_counter_ns() - t1) / 1e6)
        m.check("replay")
        _ = token(next)
        times.append(Float64(perf_counter_ns() - t) / 1e6)
        wrong += compare(logits, i + 1)
    print(SLOTS, "slots, replayed:", STEPS, "tokens,", wrong, "of", STEPS * VOCAB, "numbers differ; ms a token, median", median(times^), "of it in replay()", median(own^))
    _ = weights^
    _ = names^
    _ = zeros^
    _ = one^
    _ = hosts^
    _ = rows^
    _ = right^
    _ = start^
    _ = ends^
    _ = key^
    _ = given^
    _ = count^
    _ = row_there^
    _ = ends_there^
    _ = start_there^
