"""Motion datasets: variable-length skeletal animation clips with text
captions.

Loaders upload flat [T, F] f32 feature rows plus [N] clip metadata;
per-sample [L, F] slices preserve variable clip lengths. Captions and
split membership stay host-side; batching requires an explicit padding
or windowing policy.
"""

from .combat_motion import CombatMotion
from .combat_motion_raw import CombatMotionRaw

__all__ = ["CombatMotion", "CombatMotionRaw"]
