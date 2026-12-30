"""What the engine asks of the GPU's maker. All other files take it from here; another maker needs a file beside nvidia.mojo with the same names."""

from .nvidia import CONTEXT, Gpu, SPARE
