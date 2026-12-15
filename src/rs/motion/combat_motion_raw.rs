//! CombatMotionRaw (CMR) as a variable-length motion
//! [`oa::data::Dataset`].
//!
//! `CombatMotionRaw.zip` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `combat_motion_raw/1.0.0`. The AnimationGPT corpus carries 14,883
//! game-derived combat clips in the HumanML3D layout: 20 Hz, 22-joint,
//! 263-feature `new_joint_vecs` rows, `[T, 22, 3]` `new_joints`
//! positions, one keyword-concatenated caption per clip, and
//! `train`/`val`/`test`/`train_val` membership files. CMR is the raw
//! superset of [`CombatMotion`](crate::motion::CombatMotion); its single
//! captions are weaker than CMP's curated triples — weight or re-caption
//! accordingly.
//!
//! `get_item` returns one variable-length `[L, 263]` device slice.
//! Feature rows are raw upstream values; Mean/Std standardization is the
//! workload's contract, not the pack's. Variable lengths do not collate
//! into a dense batch; callers choose a padding, truncation, or
//! windowing policy.

#[path = "combat_motion_raw.gen.rs"]
mod generated;

pub(crate) use generated::COMBAT_MOTION_RAW_PACK;
pub use generated::{
	CLIP_COUNT, CombatMotionRawConfig, CombatMotionRawSplit, FEATURE_DIM, JOINT_COUNT,
	SAMPLE_RATE_HZ, SPLIT_NAMES,
};

super::humanml3d::loader!(
	CombatMotionRaw,
	CombatMotionRawConfig,
	CombatMotionRawSplit,
	CombatMotionRawCaption,
	CombatMotionRawClipInfo,
	COMBAT_MOTION_RAW_PACK,
	"CombatMotionRaw.zip"
);
