//! Host and device SmartWatch Gestures contract tests.

use oa::data::Dataset;
use oads::time_series::smartwatch_gestures::SmartwatchGestureInfo;
use oads::{SmartwatchGestures, SmartwatchGesturesConfig};

fn assert_close(actual: f32, expected: f32) {
	assert!(
		(actual - expected).abs() <= 0.000_01,
		"expected {expected}, got {actual}"
	);
}

#[test]
#[ignore = "requires network or cached smartwatch_gestures pack"]
fn smartwatch_gestures_decodes_elapsed_clocks_and_metadata() -> oa::Result<()> {
	let decoded = SmartwatchGestures::decode(&SmartwatchGesturesConfig::default())?;
	let events = decoded.matrix("events")?;
	let lengths = decoded.matrix("event_lengths")?;
	let gestures = decoded.matrix("gestures")?;
	let participants = decoded.matrix("participants")?;
	let attempts = decoded.matrix("attempts")?;

	assert_eq!(events.shape, [64_070, 6]);
	assert_eq!(lengths.shape, [3_251]);
	assert_eq!(gestures.shape, [3_251]);
	assert_eq!(participants.shape, [3_251]);
	assert_eq!(attempts.shape, [3_251]);
	assert_eq!(lengths.values.iter().sum::<f32>(), 64_070.0);
	assert_eq!(lengths.values.iter().copied().reduce(f32::min), Some(10.0));
	assert_eq!(lengths.values.iter().copied().reduce(f32::max), Some(51.0));

	for (actual, expected) in events.values[..6]
		.iter()
		.zip([0.0, 0.0, 0.0, 1.532_289, -0.919_373, 10.113_108])
	{
		assert_close(*actual, expected);
	}
	for (actual, expected) in
		events.values[6..12]
			.iter()
			.zip([110.0, 109.802_246, 110.0, 0.919_373, -0.919_373, 9.959_879])
	{
		assert_close(*actual, expected);
	}

	let text = decoded
		.text
		.as_deref()
		.expect("smartwatch metadata must be present");
	let records: Vec<SmartwatchGestureInfo> =
		serde_json::from_str(text).expect("smartwatch metadata must deserialize");
	assert_eq!(records.len(), 3_251);
	let first = &records[0];
	assert_eq!(first.key, 10_101);
	assert_eq!(first.path, "gestures-dataset/U01/01/01.txt");
	assert_eq!(first.participant, 1);
	assert_eq!(first.attempt, 1);
	assert_eq!(first.gesture, 0);
	assert_eq!(first.length, 14);
	assert_eq!(first.start_time_millis, 1_384_186_054_309);
	assert_eq!(first.start_time_nanos, 78_952_598_976_553);
	assert_eq!(first.start_time_event, 1_452_892_000_000);

	let last = &records[3_250];
	assert_eq!(last.key, 82_020);
	assert_eq!(last.path, "gestures-dataset/U08/20/20.txt");
	assert_eq!(last.participant, 8);
	assert_eq!(last.attempt, 20);
	assert_eq!(last.gesture, 19);
	assert_eq!(last.length, 20);
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan device and network or cached smartwatch_gestures pack"]
fn smartwatch_gestures_loads_variable_length_sequences() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	let dataset = SmartwatchGestures::load_on(&runtime, &SmartwatchGesturesConfig::default())?;
	assert_eq!(dataset.len(), 3_251);
	assert_eq!(dataset.count(), 3_251);
	assert_eq!(dataset.events().shape(), &[64_070, 6]);
	assert_eq!(dataset.event_lengths().shape(), &[3_251]);
	assert_eq!(dataset.gestures().shape(), &[3_251]);
	assert_eq!(dataset.participants().shape(), &[3_251]);
	assert_eq!(dataset.attempts().shape(), &[3_251]);
	assert_eq!(dataset.records()[0].path, "gestures-dataset/U01/01/01.txt");

	let first = dataset.sequence(0)?;
	assert_eq!(first.shape(), &[14, 6]);
	let values = first.read::<f32>()?;
	for (actual, expected) in values[..6]
		.iter()
		.zip([0.0, 0.0, 0.0, 1.532_289, -0.919_373, 10.113_108])
	{
		assert_close(*actual, expected);
	}

	let sample = dataset.get_sample(0)?;
	assert_eq!(sample.x.shape(), &[14, 6]);
	assert_eq!(sample.y.expect("gesture label").read::<f32>()?, [0.0]);
	assert_eq!(dataset.sequence(3_250)?.shape(), &[20, 6]);
	assert!(dataset.sequence(-1).is_err());
	assert!(dataset.sequence(3_251).is_err());
	Ok(())
}
