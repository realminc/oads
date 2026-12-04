//! Device-side math_qa contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached math_qa pack"]
fn math_qa_decodes_fields_and_labels() -> oa::Result<()> {
	use oads::text::math_qa::{MathQa, MathQaConfig, MathQaSplit};
	let engine = engine()?;

	let train = MathQa::load_on(
		&engine,
		&MathQaConfig {
			split: MathQaSplit::Train,
			..MathQaConfig::default()
		},
	)?;
	assert_eq!(train.len(), 29837);
	assert_eq!(train.split(), MathQaSplit::Train);
	assert_eq!(train.problem()?.shape()[0], 29837);
	assert_eq!(train.options()?.shape()[0], 29837);
	assert!(train.labels().is_some());

	// First train row starts "the banker ' s gain of a certain sum";
	// correct option 'a' -> label 0.
	let problem = train.problem()?.read_f32()?;
	let text: String = problem[..36].iter().map(|b| *b as u8 as char).collect();
	assert_eq!(text, "the banker ' s gain of a certain sum");
	assert_eq!(train.labels().unwrap().read_f32()?[0], 0.0);
	assert!(train.get_sample(0)?.y.is_some());

	let validation = MathQa::load_on(
		&engine,
		&MathQaConfig {
			split: MathQaSplit::Validation,
			..MathQaConfig::default()
		},
	)?;
	assert_eq!(validation.len(), 4475);
	let test = MathQa::load_on(
		&engine,
		&MathQaConfig {
			split: MathQaSplit::Test,
			..MathQaConfig::default()
		},
	)?;
	assert_eq!(test.len(), 2985);
	Ok(())
}
