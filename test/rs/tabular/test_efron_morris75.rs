//! Device-side efron_morris75 contract. Requires a Vulkan device; the
//! pack is fetched once into `OA_DATA_DIR` (or `~/.oads`) and reused.

use oa::data::Dataset;

fn engine() -> oa::Result<oa::Runtime> {
	let selection = match std::env::var("OA_TEST_DEVICE_INDEX") {
		Ok(index) => oa::DeviceSelection::Index(
			index
				.parse()
				.expect("OA_TEST_DEVICE_INDEX must be a nonnegative integer"),
		),
		Err(std::env::VarError::NotPresent) => oa::DeviceSelection::Automatic,
		Err(_) => panic!("OA_TEST_DEVICE_INDEX must be Unicode"),
	};
	let engine = oa::Runtime::builder().devices(selection).build()?;
	oa::Runtime::set_default(engine.clone());
	Ok(engine)
}

#[test]
#[ignore = "requires a Vulkan device and network or cached efron_morris75 pack"]
fn efron_morris75_decodes_players_and_fields() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::EfronMorris75::load_on(&engine, &oads::EfronMorris75Config::default())?;
	assert_eq!(dataset.len(), 18);
	assert_eq!(dataset.features().shape(), &[18, 8]);
	assert_eq!(oads::tabular::efron_morris75::FIELDS.len(), 8);
	assert_eq!(dataset.names().len(), 18);
	assert_eq!(dataset.names()[0], "Roberto Clemente");

	// First row: At-Bats 45, Hits 18, BattingAverage 0.4,
	// RemainingAt-Bats 367, RemainingAverage 0.346, SeasonAt-Bats 412,
	// SeasonHits 145, SeasonAverage 0.352.
	let row = dataset.get_item(0)?.read_f32()?;
	assert_eq!(row, [45.0, 18.0, 0.4, 367.0, 0.346, 412.0, 145.0, 0.352]);
	let sample = dataset.get_sample(0)?;
	assert!(sample.y.is_none());
	Ok(())
}
