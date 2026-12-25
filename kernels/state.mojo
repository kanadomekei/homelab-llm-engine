"""The layout of the cache's state: one row of Int32 for each layer. The same as in engine/engine.mojo; its width also in models/shared/layers.py.

All zero means an empty cache. N is MAX_EXPERTS.
"""

comptime MAX_EXPERTS = 256
"""Most experts, and most slots, per layer. Also the resolve kernel's thread count."""

comptime OWNER = 0  # [N] expert held by each slot, plus one; 0 = empty
comptime STAMP = MAX_EXPERTS  # [N] call number that last used each slot
comptime CLOCK = 2 * MAX_EXPERTS  # calls so far
comptime MISSES = CLOCK + 1  # misses queued by the last call
comptime OVERFLOW = CLOCK + 2  # calls refused so far
comptime TOTAL_NEED = CLOCK + 3  # distinct experts requested so far
comptime TOTAL_MISS = CLOCK + 4  # misses so far
comptime USED = CLOCK + 5  # how many slots the last call uses
comptime MISS_SLOT = CLOCK + 8  # [N] slot filled by each miss
comptime MISS_EXPERT = MISS_SLOT + MAX_EXPERTS  # [N] expert of each miss
comptime USED_SLOT = MISS_EXPERT + MAX_EXPERTS  # [N] the slots the last call uses
comptime PENDING = USED_SLOT + MAX_EXPERTS  # [N] 1 for the experts left to the next pass
comptime STATE_WIDTH = PENDING + MAX_EXPERTS
