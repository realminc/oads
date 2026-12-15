//! Host and device CombatMotionProcessed contract tests.

use oa::data::Dataset;
use oads::motion::combat_motion::CombatMotionClipInfo;
use oads::{CombatMotion, CombatMotionConfig, CombatMotionSplit};

fn bounded(split: CombatMotionSplit, count: usize) -> CombatMotionConfig {
	CombatMotionConfig {
		split,
		count: Some(count),
		cache_dir: None,
	}
}

#[test]
#[ignore = "requires network or cached combat_motion pack"]
fn combat_motion_decodes_train_split_clips_and_metadata() -> oa::Result<()> {
	let decoded = CombatMotion::decode(&bounded(CombatMotionSplit::Train, 8))?;
	let motions = decoded.matrix("motions")?;
	let joints = decoded.matrix("joints")?;
	let lengths = decoded.matrix("clip_lengths")?;
	let masks = decoded.matrix("split_masks")?;
	let mean = decoded.matrix("mean")?;
	let std = decoded.matrix("std")?;

	assert_eq!(motions.shape.len(), 2);
	assert_eq!(motions.shape[1], 263);
	assert_eq!(joints.shape[1], 66);
	assert_eq!(motions.shape[0], joints.shape[0]);
	assert_eq!(lengths.shape, [8]);
	assert_eq!(masks.shape, [8, 4]);
	assert_eq!(mean.shape, [263]);
	assert_eq!(std.shape, [263]);
	assert_eq!(
		lengths.values.iter().sum::<f32>() as usize,
		motions.shape[0]
	);
	for mask in masks.values.as_chunks::<4>().0 {
		assert_eq!(mask[0], 1.0, "train clips carry the train mask");
		assert_eq!(mask[0] + mask[1], mask[3], "train_val equals train|val");
	}
	assert!(
		std
			.values
			.iter()
			.all(|value| value.is_finite() && *value > 0.0)
	);

	let text = decoded
		.text
		.as_deref()
		.expect("combat_motion metadata must be present");
	let records: Vec<CombatMotionClipInfo> =
		serde_json::from_str(text).expect("combat_motion metadata must deserialize");
	assert_eq!(records.len(), 8);
	assert_eq!(records[0].clip_id, "CMP000001");
	assert_eq!(records[0].captions.len(), 3);
	assert_eq!(
		records[0].captions[0].text,
		"a man Idle ,root motion get In-Place,Steady and Uniform Speed."
	);
	assert!(records[0].captions[0].tagged.starts_with("a/DET"));
	assert_eq!(records[0].captions[0].range_seconds, None);
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan device and network or cached combat_motion pack"]
fn combat_motion_loads_variable_length_clips() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	let dataset = CombatMotion::load_on(&runtime, &bounded(CombatMotionSplit::Val, 4))?;
	assert_eq!(dataset.len(), 4);
	assert_eq!(dataset.count(), 4);
	assert_eq!(dataset.motions().shape()[1], 263);
	assert_eq!(dataset.joints().shape()[1], 66);
	assert_eq!(dataset.clip_lengths().shape(), &[4]);
	assert_eq!(dataset.split_masks().shape(), &[4, 4]);
	assert_eq!(dataset.mean().shape(), &[263]);
	assert_eq!(dataset.records()[0].clip_id, "CMP000003");

	let first = dataset.motion(0)?;
	assert_eq!(first.shape()[1], 263);
	assert_eq!(first.shape()[0] as f32, dataset.records()[0].frames as f32);
	let sample = dataset.get_sample(0)?;
	assert_eq!(sample.x.shape()[1], 263);
	assert_eq!(sample.y.expect("joint positions").shape()[1], 66);
	assert_eq!(dataset.captions(0)?.len(), 3);
	assert!(dataset.motion(-1).is_err());
	assert!(dataset.motion(4).is_err());
	Ok(())
}
