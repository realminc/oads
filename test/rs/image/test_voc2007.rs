//! Device-side PASCAL VOC 2007 detection contract. Requires a Vulkan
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
#[ignore = "requires a Vulkan device and network or cached voc2007 pack"]
fn voc2007_indexes_and_decodes_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Voc2007::load_on(&engine, &oads::Voc2007Config::default())?;
	assert_eq!(dataset.len(), 2_501);
	assert_eq!(dataset.classes().len(), 20);
	assert_eq!(dataset.classes()[0], "aeroplane");

	// Official train list starts with 000012. Its XML records a 500×333
	// image and one car box at [156, 97, 351, 270].
	assert!(dataset.path(0)?.ends_with("000012.jpg"));
	let sample = dataset.get_sample(0)?;
	assert_eq!(sample.x.shape(), &[3, 333, 500]);
	let boxes = sample.y.expect("detection labels");
	assert_eq!(boxes.shape(), &[1, 5]);
	assert_eq!(&dataset.classes()[6], "car");
	assert_eq!(boxes.read::<f32>()?, vec![156.0, 97.0, 351.0, 270.0, 6.0]);

	let last = dataset.get_sample(2_500)?;
	assert_eq!(last.y.expect("detection labels").shape()[1], 5);
	for invalid in [-1, dataset.len()] {
		assert_eq!(
			dataset
				.boxes_at(invalid)
				.err()
				.expect("invalid index")
				.kind(),
			oa::ErrorKind::OutOfRange,
		);
	}
	Ok(())
}
