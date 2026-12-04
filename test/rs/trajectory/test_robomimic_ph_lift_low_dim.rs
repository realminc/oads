//! Host and device robomimic Lift PH low-dim contract tests.

use oa::data::Dataset;
use oads::trajectory::robomimic_ph_lift_low_dim::{
	MASK_NAMES, OBSERVATION_FIELDS, OBSERVATION_WIDTHS, RobomimicEpisodeInfo,
};
use oads::{RobomimicPhLiftLowDim, RobomimicPhLiftLowDimConfig};

fn assert_close(actual: f32, expected: f32) {
	assert!(
		(actual - expected).abs() <= 0.000_001,
		"expected {expected}, got {actual}"
	);
}

#[test]
#[ignore = "requires network or cached robomimic_ph_lift_low_dim pack"]
fn robomimic_ph_lift_low_dim_decodes_trajectories_and_metadata() -> oa::Result<()> {
	let decoded = RobomimicPhLiftLowDim::decode(&RobomimicPhLiftLowDimConfig::default())?;
	let observations = decoded.matrix("observations")?;
	let actions = decoded.matrix("actions")?;
	let rewards = decoded.matrix("rewards")?;
	let discounts = decoded.matrix("discounts")?;
	let flags = decoded.matrix("flags")?;
	let states = decoded.matrix("states")?;
	let lengths = decoded.matrix("step_lengths")?;
	let horizons = decoded.matrix("horizons")?;
	let episodes = decoded.matrix("episodes")?;
	let masks = decoded.matrix("masks")?;

	assert_eq!(observations.shape, [9_866, 55]);
	assert_eq!(actions.shape, [9_866, 7]);
	assert_eq!(rewards.shape, [9_866]);
	assert_eq!(discounts.shape, [9_866]);
	assert_eq!(flags.shape, [9_866, 3]);
	assert_eq!(states.shape, [9_866, 32]);
	assert_eq!(lengths.shape, [200]);
	assert_eq!(horizons.shape, [200]);
	assert_eq!(episodes.shape, [200]);
	assert_eq!(masks.shape, [200, 8]);
	assert_eq!(lengths.values.iter().sum::<f32>(), 9_866.0);
	assert_eq!(lengths.values.iter().copied().reduce(f32::min), Some(37.0));
	assert_eq!(lengths.values.iter().copied().reduce(f32::max), Some(65.0));

	for (actual, expected) in observations.values[..15].iter().zip([
		0.026_449_414,
		0.026_981_257,
		0.831_424_06,
		0.0,
		0.0,
		0.969_109_4,
		0.246_631_19,
		-0.116_943_59,
		-0.042_210_724,
		0.180_423_9,
		-0.090_494_18,
		-0.015_229_465,
		1.011_848,
		0.997_227_6,
		-0.007_232_815,
	]) {
		assert_close(*actual, expected);
	}
	for (actual, expected) in actions.values[..7].iter().zip([
		-0.0,
		0.0,
		0.0,
		0.003_814_974,
		0.148_207_13,
		0.014_479_021,
		-1.0,
	]) {
		assert_close(*actual, expected);
	}
	assert_eq!(flags.values[..6], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
	assert_eq!(flags.values[177..180], [0.0, 1.0, 0.0]);
	assert_eq!(rewards.values[55..60], [1.0, 1.0, 1.0, 1.0, 0.0]);
	assert_eq!(discounts.values[55..60], [1.0, 1.0, 1.0, 1.0, 0.0]);
	for (column, expected) in [180.0, 20.0, 40.0, 36.0, 4.0, 100.0, 90.0, 10.0]
		.iter()
		.enumerate()
	{
		let actual = (0..200)
			.map(|row| masks.values[row * MASK_NAMES.len() + column])
			.sum::<f32>();
		assert_eq!(actual, *expected);
	}

	let text = decoded
		.text
		.as_deref()
		.expect("robomimic metadata must be present");
	let records: Vec<RobomimicEpisodeInfo> =
		serde_json::from_str(text).expect("robomimic metadata must deserialize");
	assert_eq!(records.len(), 200);
	assert_eq!(records[0].episode_id, "demo_0");
	assert_eq!(records[0].demo, 0);
	assert_eq!(records[0].steps, 60);
	assert_eq!(records[0].source_steps, 59);
	assert_eq!(records[0].horizon, 400);
	assert_eq!(
		records[0].masks,
		[false, true, false, false, false, false, false, false]
	);
	assert_eq!(records[2].episode_id, "demo_10");
	assert_eq!(
		records[2].masks,
		[true, false, true, true, false, true, true, false]
	);
	assert_eq!(records[199].episode_id, "demo_99");
	assert_eq!(OBSERVATION_FIELDS.len(), OBSERVATION_WIDTHS.len());
	assert_eq!(OBSERVATION_WIDTHS.iter().sum::<usize>(), 55);
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan device and network or cached robomimic_ph_lift_low_dim pack"]
fn robomimic_ph_lift_low_dim_loads_variable_length_episodes() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	let dataset = RobomimicPhLiftLowDim::load_on(&runtime, &RobomimicPhLiftLowDimConfig::default())?;
	assert_eq!(dataset.len(), 200);
	assert_eq!(dataset.count(), 200);
	assert_eq!(dataset.observations().shape(), &[9_866, 55]);
	assert_eq!(dataset.actions().shape(), &[9_866, 7]);
	assert_eq!(dataset.rewards().shape(), &[9_866]);
	assert_eq!(dataset.discounts().shape(), &[9_866]);
	assert_eq!(dataset.flags().shape(), &[9_866, 3]);
	assert_eq!(dataset.states().shape(), &[9_866, 32]);
	assert_eq!(dataset.step_lengths().shape(), &[200]);
	assert_eq!(dataset.records()[0].episode_id, "demo_0");

	let first = dataset.observation(0)?;
	assert_eq!(first.shape(), &[60, 55]);
	let values = first.read::<f32>()?;
	for (actual, expected) in values[..3]
		.iter()
		.zip([0.026_449_414, 0.026_981_257, 0.831_424_06])
	{
		assert_close(*actual, expected);
	}
	let field = dataset.observation_field(0, 1)?;
	assert_eq!(field.shape(), &[60, 3]);
	assert_close(field.read::<f32>()?[0], -0.090_494_18);
	assert_eq!(dataset.action(0)?.shape(), &[60, 7]);
	assert_eq!(dataset.state(0)?.shape(), &[60, 32]);
	assert_eq!(dataset.flag(0)?.shape(), &[60, 3]);
	assert_eq!(dataset.reward(0)?.shape(), &[60]);
	assert_eq!(dataset.discount(0)?.shape(), &[60]);

	let sample = dataset.get_sample(0)?;
	assert_eq!(sample.x.shape(), &[60, 55]);
	assert_eq!(sample.y.expect("action target").shape(), &[60, 7]);
	assert_eq!(dataset.observation(199)?.shape(), &[47, 55]);
	assert!(dataset.observation(-1).is_err());
	assert!(dataset.observation(200).is_err());
	assert!(
		dataset
			.observation_field(0, OBSERVATION_FIELDS.len())
			.is_err()
	);
	Ok(())
}
