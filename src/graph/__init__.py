"""Visible P1 observations -> typed sparse graphs and action features."""
from importlib.util import find_spec

# P1 alone supports a standard-library install without PyTorch.
if find_spec("torch") is not None:
    from .build import Graph, build, shortlist
