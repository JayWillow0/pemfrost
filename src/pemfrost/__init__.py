"""pemfrost: extensible Python framework for PEM fuel cell cold-start modeling.

Importing ``pemfrost`` requires only NumPy and SciPy. Heavy optional dependencies
(CasADi for ``pemfrost.macro``, PyVista/Matplotlib for ``pemfrost.viz``) are
imported lazily when those subpackages are accessed.
"""

from __future__ import annotations

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
