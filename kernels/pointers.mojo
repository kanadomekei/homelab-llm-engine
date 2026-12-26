"""Pointer and workspace helpers for launching Mojo GPU kernels."""

from extensibility import TileTensorable
from extensibility.workspace import Workspace, workspace_to_tile_tensor


@always_inline
def align_256(n: Int) -> Int:
    """Rounds a byte count up to a 256-byte boundary for GPU vector alignment."""
    return (n + 255) & ~255


@always_inline
def mut_ptr[T: DType](t: Some[TileTensorable]) -> MutPointer[Scalar[T], MutUntrackedOrigin]:
    """Returns an untracked mutable pointer to a tile-tensorable op argument."""
    return t.to_tile_tensor[T]().unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()


@always_inline
def imm_ptr[T: DType](t: Some[TileTensorable]) -> ImmPointer[Scalar[T], ImmUntrackedOrigin]:
    """Returns an untracked immutable pointer to a tile-tensorable op argument."""
    return t.to_tile_tensor[T]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()


@always_inline
def as_mut[T: DType](p: Pointer[Scalar[T], _]) -> MutPointer[Scalar[T], MutUntrackedOrigin]:
    """Drops origin tracking from a mutable pointer for GPU kernel arguments."""
    return p.unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()


@always_inline
def as_imm[T: DType](p: Pointer[Scalar[T], _]) -> ImmPointer[Scalar[T], ImmUntrackedOrigin]:
    """Drops origin tracking from a pointer as an immutable GPU kernel argument."""
    return p.as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()


@always_inline
def ws_mut[T: DType](ws: Some[Workspace], total_bytes: Int, byte_offset: Int = 0) -> MutPointer[Scalar[T], MutUntrackedOrigin]:
    """Views a workspace buffer at `byte_offset` as an untracked mutable pointer of `T`."""
    var base = workspace_to_tile_tensor[.uint8](ws, total_bytes).unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    return base.unsafe_offset(byte_offset).unsafe_bitcast[Scalar[T]]()


@always_inline
def side_by_side(a: Int, b: Int, c: Int) -> Tuple[Int, Int, Int]:
    """Three pieces of a workspace, by their bytes: where the second and the third begin, and how much all take."""
    var second = align_256(a)
    var third = second + align_256(b)
    return (second, third, third + align_256(c))
