//! Device-side PneumoniaMNIST dataset contract. Requires a Vulkan device;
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
#[ignore = "requires a Vulkan device and network or cached pneumonia_mnist pack"]
fn pneumonia_mnist_decodes_official_splits_and_collates() -> oa::Result<()> {
	let engine = engine()?;
	for (split, rows, normal, first_label, pixels) in [
		(
			oads::PneumoniaMnistSplit::Train,
			4_708,
			1_214,
			1.0,
			[92.0, 108.0, 83.0, 163.0, 206.0, 139.0],
		),
		(
			oads::PneumoniaMnistSplit::Validation,
			524,
			135,
			1.0,
			[88.0, 81.0, 130.0, 125.0, 154.0, 117.0],
		),
		(
			oads::PneumoniaMnistSplit::Test,
			624,
			234,
			1.0,
			[62.0, 19.0, 154.0, 126.0, 191.0, 132.0],
		),
	] {
		let dataset = oads::PneumoniaMnist::load_on(
			&engine,
			&oads::PneumoniaMnistConfig {
				split,
				normalize: false,
				..Default::default()
			},
		)?;
		assert_eq!(dataset.len(), rows);
		assert_eq!(dataset.split(), split);
		let n = usize::try_from(rows).expect("positive split rows");
		assert_eq!(dataset.images().shape(), &[n, 1, 28, 28]);
		assert_eq!(dataset.labels().shape(), &[n]);
		let labels = dataset.labels().read::<f32>()?;
		assert_eq!(labels.iter().filter(|&&v| v == 0.0).count(), normal);
		assert_eq!(labels.iter().filter(|&&v| v == 1.0).count(), n - normal);
		assert_eq!(labels[0], first_label);
		let image = dataset.get_item(0)?.read::<f32>()?;
		assert_eq!([0, 1, 10, 100, 377, 783].map(|index| image[index]), pixels);
	}

	let train = oads::PneumoniaMnist::load_on(&engine, &oads::PneumoniaMnistConfig::default())?;
	let first = train.get_sample(0)?;
	let second = train.get_sample(1)?;
	assert_eq!(first.x.shape(), &[1, 28, 28]);
	assert_eq!(first.y.as_ref().expect("label").shape(), &[1]);
	let batch = oa::data::collate(&[first, second])?;
	assert_eq!(batch.x.shape(), &[2, 1, 28, 28]);
	assert_eq!(batch.y.as_ref().expect("labels").shape(), &[2, 1]);
	assert!(
		train
			.images()
			.read::<f32>()?
			.iter()
			.all(|&v| (0.0..=1.0).contains(&v))
	);
	assert_eq!(oads::image::pneumonia_mnist::NAMES, ["Normal", "Pneumonia"]);
	Ok(())
}
