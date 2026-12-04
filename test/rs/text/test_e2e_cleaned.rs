//! Device-side e2e_cleaned contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached e2e_cleaned pack"]
fn e2e_cleaned_decodes_fields_and_fixed_flags() -> oa::Result<()> {
	use oads::text::e2e_cleaned::{E2eCleaned, E2eCleanedConfig, E2eCleanedSplit};
	let engine = engine()?;

	let train = E2eCleaned::load_on(
		&engine,
		&E2eCleanedConfig {
			split: E2eCleanedSplit::Train,
			..E2eCleanedConfig::default()
		},
	)?;
	assert_eq!(train.len(), 33525);
	assert_eq!(train.split(), E2eCleanedSplit::Train);
	assert_eq!(train.mr()?.shape()[0], 33525);
	assert_eq!(train.reference()?.shape()[0], 33525);
	assert!(train.fixed().is_some());

	// First train row: mr "name[The Eagle], eatType[coffee shop]...",
	// fixed flag 0.
	let mr = train.mr()?.read_f32()?;
	let text: String = mr[..14].iter().map(|b| *b as u8 as char).collect();
	assert_eq!(text, "name[The Eagle");
	assert_eq!(train.fixed().unwrap().read_f32()?[0], 0.0);
	assert!(train.get_sample(0)?.y.is_some());

	// Cleaning split is roughly even: 16,816 fixed / 16,709 unchanged.
	let fixed = train.fixed().unwrap().read_f32()?;
	assert_eq!(fixed.iter().filter(|v| **v == 1.0).count(), 16816);

	let validation = E2eCleaned::load_on(
		&engine,
		&E2eCleanedConfig {
			split: E2eCleanedSplit::Validation,
			..E2eCleanedConfig::default()
		},
	)?;
	assert_eq!(validation.len(), 4299);
	let test = E2eCleaned::load_on(
		&engine,
		&E2eCleanedConfig {
			split: E2eCleanedSplit::Test,
			..E2eCleanedConfig::default()
		},
	)?;
	assert_eq!(test.len(), 4693);
	Ok(())
}
