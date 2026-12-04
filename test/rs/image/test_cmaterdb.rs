//! Device-side CMATERdb dataset contract. Requires a Vulkan device;
//! the pack is fetched once into `OA_DATA_DIR` (or `~/.oads`) and reused.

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
#[ignore = "requires a Vulkan device and network or cached cmaterdb pack"]
fn cmaterdb_loads_bangla_train_and_test() -> oa::Result<()> {
	let engine = engine()?;
	let train = oads::Cmaterdb::load_on(&engine, &oads::CmaterdbConfig::default())?;
	assert_eq!(train.len(), 5_000);
	assert_eq!(train.images().shape(), &[5_000, 3, 32, 32]);
	let labels = train.labels().read::<f32>()?;
	assert!(
		labels
			.iter()
			.all(|v| *v == v.trunc() && (0.0..=9.0).contains(v))
	);
	assert!(labels.iter().all(|&v| (0..10).contains(&(v as i32))));

	let config = oads::CmaterdbConfig {
		split: oads::CmaterdbSplit::Test,
		..oads::CmaterdbConfig::default()
	};
	let test = oads::Cmaterdb::load_on(&engine, &config)?;
	assert_eq!(test.len(), 1_000);
	assert_eq!(test.images().shape(), &[1_000, 3, 32, 32]);

	let batch = oa::data::collate(&[train.get_sample(0)?, train.get_sample(1)?])?;
	assert_eq!(batch.x.shape(), &[2, 3, 32, 32]);
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan device and network or cached cmaterdb pack"]
fn cmaterdb_loads_devanagari_and_telugu() -> oa::Result<()> {
	let engine = engine()?;
	for (script, train_n, test_n) in [
		(
			oads::image::CmaterdbScript::Devanagari,
			2_500usize,
			500usize,
		),
		(oads::image::CmaterdbScript::Telugu, 2_500, 500),
	] {
		let train = oads::Cmaterdb::load_on(
			&engine,
			&oads::CmaterdbConfig {
				script,
				..oads::CmaterdbConfig::default()
			},
		)?;
		assert_eq!(train.len() as usize, train_n);
		assert_eq!(train.images().shape(), &[train_n, 3, 32, 32]);

		let test = oads::Cmaterdb::load_on(
			&engine,
			&oads::CmaterdbConfig {
				split: oads::CmaterdbSplit::Test,
				script,
				..oads::CmaterdbConfig::default()
			},
		)?;
		assert_eq!(test.len() as usize, test_n);
	}
	Ok(())
}
