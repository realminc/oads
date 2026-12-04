use oa::data::Dataset;
use oads::{BillSum, BillSumConfig, BillSumSplit};

#[test]
#[ignore = "requires a Vulkan device and network or cached BillSum pack"]
fn billsum_matches_all_tfds_splits() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	for (split, count, document, summary, title) in [
		(BillSumSplit::Train, 18_949, 5_026, 1_561, 112),
		(BillSumSplit::Test, 3_269, 6_677, 2_167, 77),
		(BillSumSplit::CaTest, 1_237, 8_249, 1_187, 123),
	] {
		let config = BillSumConfig {
			split,
			..Default::default()
		};
		let data = BillSum::load_on(&runtime, &config)?;
		assert_eq!(data.len(), count);
		let first = data.record(0)?;
		assert_eq!(first.text.len(), document);
		assert_eq!(first.summary.len(), summary);
		assert_eq!(first.title.len(), title);
		let sample = data.get_sample(0)?;
		assert_eq!(sample.x.read::<u8>()?, first.text.as_bytes());
		assert_eq!(
			sample.y.expect("summary").read::<u8>()?,
			first.summary.as_bytes()
		);
		assert!(data.record(count).is_err());
	}
	let prefix = BillSum::load_on(
		&runtime,
		&BillSumConfig {
			count: Some(0),
			..Default::default()
		},
	)?;
	assert_eq!(prefix.len(), 0);
	Ok(())
}
