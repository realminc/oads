//! Device-side definite_pronoun_resolution contract. Requires a Vulkan
//! device; the pack is fetched once into `OA_DATA_DIR` (or `~/.oads`)
//! and reused.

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
#[ignore = "requires a Vulkan device and network or cached definite_pronoun_resolution pack"]
fn definite_pronoun_resolution_decodes_records_and_labels() -> oa::Result<()> {
	use oads::text::definite_pronoun_resolution::{
		DefinitePronounResolution, DefinitePronounResolutionConfig, DefinitePronounResolutionSplit,
	};
	let engine = engine()?;

	let train = DefinitePronounResolution::load_on(
		&engine,
		&DefinitePronounResolutionConfig {
			split: DefinitePronounResolutionSplit::Train,
			..DefinitePronounResolutionConfig::default()
		},
	)?;
	assert_eq!(train.len(), 1322);
	assert_eq!(train.split(), DefinitePronounResolutionSplit::Train);
	assert_eq!(train.sentence()?.shape()[0], 1322);
	assert_eq!(train.pronoun()?.shape()[0], 1322);
	assert!(train.labels().is_some());

	// First record: "The bee landed on the flower because it had
	// pollen." / pronoun "it" / candidates "The bee","the flower" /
	// correct "the flower" -> label 1.
	let sentence = train.sentence()?.read_f32()?;
	let text: String = sentence[..51].iter().map(|b| *b as u8 as char).collect();
	assert_eq!(text, "The bee landed on the flower because it had pollen.");
	assert_eq!(train.labels().unwrap().read_f32()?[0], 1.0);
	assert!(train.get_sample(0)?.y.is_some());

	let test = DefinitePronounResolution::load_on(
		&engine,
		&DefinitePronounResolutionConfig {
			split: DefinitePronounResolutionSplit::Test,
			..DefinitePronounResolutionConfig::default()
		},
	)?;
	assert_eq!(test.len(), 564);
	Ok(())
}
