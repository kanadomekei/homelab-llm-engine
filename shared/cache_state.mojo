"""The layout of the cache's state: one row of Int32 for each layer. The kernels and the engine both take it from here.

STATE_WIDTH is also in format/shared.json, for the graph. All zero means an empty cache. N is MAX_EXPERTS.
"""

from .agreed import CACHE_STATE

comptime MAX_EXPERTS = 256
"""Most experts, and most slots, per layer. Also the resolve kernel's thread count."""

comptime OWNER = 0  # [N] expert held by each slot, plus one; 0 = empty
comptime WORTH = MAX_EXPERTS  # [N] how much each expert has been used, the last tokens counting most: a Float32 (lookup.mojo)
comptime CLOCK = 2 * MAX_EXPERTS  # tokens so far
comptime MISSES = CLOCK + 1  # misses queued by the last call
comptime TOTAL_NEED = CLOCK + 2  # distinct experts requested so far
comptime TOTAL_MISS = CLOCK + 3  # misses so far
comptime USED = CLOCK + 4  # how many slots the last call uses
comptime MISS_SLOT = CLOCK + 8  # [N] slot filled by each miss
comptime MISS_EXPERT = MISS_SLOT + MAX_EXPERTS  # [N] expert of each miss
comptime USED_SLOT = MISS_EXPERT + MAX_EXPERTS  # [N] the slots the last call uses
comptime PENDING = USED_SLOT + MAX_EXPERTS  # [N] 1 for the experts left to the next pass
comptime STATE_WIDTH = CACHE_STATE  # PENDING + MAX_EXPERTS: tests/engine/test_format.mojo compares them
