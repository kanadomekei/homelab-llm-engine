"""MAX's two grouped products, reading their weights straight from a pool, for timing only."""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from linalg.grouped_gemv import grouped_gemv_decode
from linalg.grouped_matmul import grouped_matmul
from max.gpu.host import DeviceContext


@extensibility.register("bench.matmul")
struct BenchMatmul:
    """`matmul.grouped.ragged` with its weights read straight from a pool, which is a mutable buffer."""

    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        pool: Some[MutableInput & Tensor],
        starts: Some[Input & Tensor],
        ids: Some[Input & Tensor],
        stats: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(pool), TileTensorable)
        comptime assert conforms_to(type_of(starts), TileTensorable)
        comptime assert conforms_to(type_of(ids), TileTensorable)
        comptime assert conforms_to(type_of(stats), TileTensorable)
        grouped_matmul(
            c.to_tile_tensor[type_of(c).dtype](),
            a.to_tile_tensor[type_of(a).dtype]().as_imm(),
            pool.to_tile_tensor[type_of(pool).dtype]().as_imm(),
            starts.to_tile_tensor[.uint32]().as_imm(),
            ids.to_tile_tensor[.int32]().as_imm(),
            stats.to_tile_tensor[.uint32]().as_imm(),
            ctx,
        )


@extensibility.register("bench.gemv")
struct BenchGemv:
    """The same product as `bench.matmul`, by MAX's grouped GEMV: for few tokens per call.

    `max_rows` is the most tokens one expert can get, at most 8.
    """

    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        pool: Some[MutableInput & Tensor],
        starts: Some[Input & Tensor],
        ids: Some[Input & Tensor],
        max_rows: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(pool), TileTensorable)
        comptime assert conforms_to(type_of(starts), TileTensorable)
        comptime assert conforms_to(type_of(ids), TileTensorable)
        var ids_t = ids.to_tile_tensor[.int32]()
        grouped_gemv_decode(
            c.to_tile_tensor[type_of(c).dtype](),
            a.to_tile_tensor[type_of(a).dtype]().as_imm(),
            pool.to_tile_tensor[type_of(pool).dtype]().as_imm(),
            starts.to_tile_tensor[.uint32]().as_imm(),
            ids_t.as_imm(),
            Int(max_rows),
            Int(ids_t.dim[0]()),
            ctx,
        )
