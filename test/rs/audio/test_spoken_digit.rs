use oa::data::{Dataset, collate};
use oads::{SpokenDigit, SpokenDigitConfig};

#[test]
#[ignore = "requires a Vulkan device and network or cached spoken_digit pack"]
fn spoken_digit_preserves_pcm_labels_and_filenames() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	let dataset = SpokenDigit::load_on(&runtime, &SpokenDigitConfig::default())?;
	assert_eq!(dataset.waveforms().shape(), &[2_500, 1, 18_262]);
	assert_eq!(dataset.len(), 2_500);
	assert_eq!(SpokenDigit::SAMPLE_RATE, 8_000);
	assert_eq!(dataset.filenames()[0], "0_george_0.wav");
	assert_eq!(dataset.filenames()[2_499], "9_yweweler_9.wav");

	let lengths = dataset.lengths().read::<f32>()?;
	let labels = dataset.labels().read::<f32>()?;
	assert_eq!(lengths[0], 2384.0);
	assert_eq!(lengths.iter().copied().reduce(f32::max), Some(18_262.0));
	let (groups, remainder) = labels.as_chunks::<250>();
	assert!(remainder.is_empty());
	for (digit, rows) in groups.iter().enumerate() {
		assert!(rows.iter().all(|&label| label == digit as f32));
	}

	let first = dataset.get_sample(0)?;
	let samples = first.x.read::<f32>()?;
	let expected: [i16; 8] = [-1489, -962, -606, 163, 1033, 1669, 2129, 2680];
	assert_eq!(
		samples[..expected.len()],
		expected.map(|pcm| f32::from(pcm) / 32_768.0)
	);
	assert!(samples[2384..].iter().all(|&sample| sample == 0.0));
	let batch = collate(&[first, dataset.get_sample(2_499)?])?;
	assert_eq!(batch.x.shape(), &[2, 1, 18_262]);
	assert_eq!(batch.y.expect("digit labels").read::<f32>()?, [0.0, 9.0]);
	Ok(())
}
