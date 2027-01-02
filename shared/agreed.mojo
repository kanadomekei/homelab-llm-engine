"""Made by `pixi run agree` from the files in format/, which say what all this is. Change it there."""

comptime VERSION = 8  # of prepared models
comptime ENGINE_SETTINGS = ["data", "prepared", "measure", "length", "vram", "keep", "disk", "spec", "chunk"]
comptime ALL = "all"  # a kind of memory
comptime WINDOW = "window"  # a kind of memory
comptime FIXED = "fixed"  # a kind of memory
comptime DELTA_HEADS = 32
comptime DELTA_KEYS = 16
comptime DELTA_HEAD = 128
comptime SEEN_BLOCK = 4
comptime SEEN_NUMBER = 64
comptime CACHE_STATE = 1544  # numbers for each layer
