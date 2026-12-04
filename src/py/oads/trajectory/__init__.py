"""Trajectory datasets: variable-length robot demonstration episodes.

Loaders upload flat [T, *] f32 observation, action, reward, flag, and
state matrices plus [N] episode metadata. Per-sample slices preserve
variable horizons; batching requires an explicit padding policy.
"""

from .robomimic_ph_lift_low_dim import RobomimicPhLiftLowDim

__all__ = ["RobomimicPhLiftLowDim"]
