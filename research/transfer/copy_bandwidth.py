import time

import max.driver as D
from max._core.driver import Usage
from max.dtype import DType

d = D.Accelerator()
U = next(getattr(Usage, n) for n in dir(Usage) if "PINNED" in n.upper() or "STAGING" in n.upper())
print("usage", U)


def pinned(n):
    return D.Buffer(DType.uint8, [n], device=d, usage=U)


for mb in (4, 13, 50):
    n = mb * 1000 * 1000
    src = pinned(n)
    dst = D.Buffer(DType.uint8, [n], device=d)
    for _ in range(20):
        dst.inplace_copy_from(src)
    d.synchronize()
    rs = []
    for _ in range(5):
        r = 40
        t = time.perf_counter()
        for _ in range(r):
            dst.inplace_copy_from(src)
        d.synchronize()
        rs.append(n * r / (time.perf_counter() - t) / 1e9)
    print(
        f"{mb} MB: median {sorted(rs)[2]:.1f} GB/s  range {min(rs):.1f}-{max(rs):.1f}; pinned={getattr(src, 'pinned', None)}"
    )
