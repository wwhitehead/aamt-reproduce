"""
aamt_reproduce — reference implementations + reproducible checks for the
AsAManThinks WP-series claims that the AAMT Mathematics Visualizer illustrates.

Honesty tiers (mirroring the visualizer):
  • proven     — deterministic mathematics; the functions here ARE the proof.
  • empirical  — outcome claims that require a model/training run; the notebooks
                 provide runnable templates, not pre-baked numbers.

© 2026 Weslyn Whitehead Jr. / AsAManThinks Research. Business Source License 1.1.
Patent pending (USPTO #64/040,504, #64/040,509, #64/040,513).
"""

__all__ = ["tera", "drrope", "hcrs"]
__version__ = "0.1.0"


# Lazy submodule access (PEP 562). Keeps `from aamt_reproduce import tera`
# working while avoiding the eager-import RuntimeWarning when a submodule is
# run directly, e.g. `python -m aamt_reproduce.tera`.
def __getattr__(name: str):
    if name in __all__:
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
