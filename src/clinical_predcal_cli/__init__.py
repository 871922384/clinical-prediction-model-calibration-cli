"""Clinical prediction model validation, calibration and decision curves.

The package is dependency-free (Python standard library only) and is intended
for methodological validation of diagnostic and prognostic models, not for
clinical decision-making.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .calibration import calibrate, delong, delong_paired  # noqa: E402
from .dca import dca, threshold_grid  # noqa: E402
from .reclassification import reclassification  # noqa: E402

__all__ = [
    "__version__",
    "calibrate",
    "delong",
    "delong_paired",
    "dca",
    "threshold_grid",
    "reclassification",
]
