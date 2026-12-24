# Speed and error of MAX's own 4-bit (Q4_0) product on tensor cores, 2,816 -> 8,192. Prints the milliseconds for 512 rows and for 1 row.
# Run: docker run --rm --network none --device nvidia.com/gpu=all -v "$PWD/research/compute:/w:ro" --entrypoint mojo modular/max-nvidia-full:26.8.0 run /w/int4_tensor_cores.mojo
from std.memory.unsafe import bitcast
from std.time import perf_counter_ns
from layout import TileTensor, row_major
from max.gpu.host import DeviceContext
from quantization.qmatmul_gpu import gpu_qint4_repack_Q4_0, matmul_gpu_qint4

def run[M: Int](ctx: DeviceContext) raises:
    comptime N = 8192
    comptime K = 2816
    comptime G = K // 32
    var ah = ctx.enqueue_create_host_buffer[.bfloat16](M * K)
    var wh = ctx.enqueue_create_host_buffer[.uint8](N * G * 18)
    var ch = ctx.enqueue_create_host_buffer[.bfloat16](M * N)
    ctx.synchronize()
    for i in range(M * K):
        ah[i] = (Float32((i * 7919 + i // K * 31) % 201 - 100) / 64).cast[.bfloat16]()
    for i in range(N * G):
        var s = bitcast[.uint8, 2](bitcast[.uint16, 1]((Float32(i * 13 % 29 + 3) / 1024).cast[.float16]()))
        wh[i * 18] = s[0]
        wh[i * 18 + 1] = s[1]
        for j in range(16):
            wh[i * 18 + 2 + j] = UInt8((i * 37 + j * 11 + i // 5 * j) % 256)
    var a = ctx.enqueue_create_buffer[.bfloat16](M * K)
    var w = ctx.enqueue_create_buffer[.uint8](N * G * 18)
    var p = ctx.enqueue_create_buffer[.uint8](N * G * 18)
    var c = ctx.enqueue_create_buffer[.bfloat16](M * N)
    ctx.enqueue_copy(a, ah)
    ctx.enqueue_copy(w, wh)
    gpu_qint4_repack_Q4_0(TileTensor(w, row_major[N, G * 18]()).as_imm(), TileTensor(p, row_major[N, G * 18]()), ctx)
    for _ in range(3):
        matmul_gpu_qint4[32](TileTensor(c, row_major[M, N]()), TileTensor(a, row_major[M, K]()).as_imm(), TileTensor(p, row_major[N, G * 18]()).as_imm(), ctx)
    ctx.synchronize()
    var t = perf_counter_ns()
    for _ in range(200):
        matmul_gpu_qint4[32](TileTensor(c, row_major[M, N]()), TileTensor(a, row_major[M, K]()).as_imm(), TileTensor(p, row_major[N, G * 18]()).as_imm(), ctx)
    ctx.synchronize()
    var ns = perf_counter_ns() - t
    ctx.enqueue_copy(ch, c)
    ctx.synchronize()
    var e: Float64 = 0
    var r: Float64 = 0
    for m in range(0, M, max(M // 4, 1)):
        for n in range(0, N, 97):
            var x: Float64 = 0
            for k in range(K):
                var b = (n * G + k // 32) * 18
                var s = bitcast[.float16, 1](bitcast[.uint16, 1](SIMD[.uint8, 2](wh[b], wh[b + 1])))
                var q = (Int(wh[b + 2 + k % 16]) >> (4 if k % 32 >= 16 else 0)) & 15
                x += Float64(ah[m * K + k].cast[.float64]()) * Float64(q - 8) * s.cast[.float64]()
            var d = ch[m * N + n].cast[.float64]() - x
            e += d * d
            r += x * x
    print("rows", M, "ms", Float64(ns) / 200 / 1e6, "relative error", (e / r) ** 0.5)

def main() raises:
    with DeviceContext() as ctx:
        run[512](ctx)
        run[1](ctx)
