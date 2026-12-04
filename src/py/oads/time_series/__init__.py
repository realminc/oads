"""Time-series datasets: variable-length multichannel sequences.

Loaders upload one flat [T, C] f32 event matrix plus [N] sequence-length
and label matrices. Per-sample [L, C] device slices preserve variable
lengths; batching requires an explicit padding or windowing policy.
"""

from .smartwatch_gestures import SmartwatchGestures

__all__ = ["SmartwatchGestures"]
