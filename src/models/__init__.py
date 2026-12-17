"""Neural models for the optional PyTorch environment."""
from importlib.util import find_spec

if find_spec("torch") is not None:
    from .bmf_hgt import BMFHGT, Output
