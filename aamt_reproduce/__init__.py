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

from . import tera, drrope, hcrs  # noqa: F401

__all__ = ["tera", "drrope", "hcrs"]
__version__ = "0.1.0"
