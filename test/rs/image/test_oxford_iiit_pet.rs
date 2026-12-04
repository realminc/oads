//! Device-side Oxford-IIIT pet dataset contract. Requires a Vulkan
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
#[ignore = "requires a Vulkan device and network or cached oxford_iiit_pet pack"]
fn oxford_iiit_pet_matches_tfds_split_and_fields() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::OxfordIiitPet::load_on(
		&engine,
		&oads::OxfordIiitPetConfig {
			size: Some((224, 224)),
			..Default::default()
		},
	)?;
	assert_eq!(dataset.len(), 3_680);
	assert_eq!(dataset.classes().len(), 37);
	assert_eq!(dataset.labels().shape(), &[3_680]);

	// Upstream trainval.txt opens with Abyssinian_100/101/102: class 1,
	// species cat. TFDS zero-bases both columns.
	assert_eq!(dataset.file_name(0)?, "Abyssinian_100.jpg");
	assert_eq!(dataset.file_name(1)?, "Abyssinian_101.jpg");
	assert_eq!(dataset.species_at(0)?, 0);
	let labels = dataset.labels().read::<f32>()?;
	assert!(labels.iter().all(|label| (0.0..37.0).contains(label)));
	assert_eq!(labels[0], 0.0);

	// Train species membership is 1,188 cats and 2,492 dogs upstream.
	let cats = (0..dataset.len())
		.map(|row| dataset.species_at(row))
		.collect::<oa::Result<Vec<_>>>()?
		.iter()
		.filter(|&&species| species == 0)
		.count();
	assert_eq!(cats, 1_188);

	// Abyssinian_100.xml: 394x500, box (151, 71, 335, 267), normalized.
	let bbox = dataset.head_bbox(0)?;
	assert!((bbox[0] - 0.142).abs() < 1e-6);
	assert!((bbox[1] - 0.383_248_7).abs() < 1e-6);
	assert!((bbox[2] - 0.534).abs() < 1e-6);
	assert!((bbox[3] - 0.850_253_8).abs() < 1e-6);

	// Every train sample carries a trimap in OA unit scaling.
	let trimap = dataset.trimap(0)?;
	assert_eq!(trimap.format(), oa::image::ImageFormat::Gray);
	let pixels = trimap.as_matrix().read_f32()?;
	assert!(
		pixels
			.iter()
			.all(|&value| [1.0 / 255.0, 2.0 / 255.0, 3.0 / 255.0].contains(&value))
	);

	let item = dataset.get_item(0)?;
	assert_eq!(item.shape(), &[3, 224, 224]);
	let sample = dataset.get_sample(3_679)?;
	let batch = oa::data::collate(&[sample])?;
	assert_eq!(batch.x.shape(), &[1, 3, 224, 224]);
	assert_eq!(batch.y.as_ref().expect("labels").shape(), &[1, 1]);
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan device and network or cached oxford_iiit_pet pack"]
fn oxford_iiit_pet_test_split_carries_no_head_boxes() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::OxfordIiitPet::load_on(
		&engine,
		&oads::OxfordIiitPetConfig {
			split: oads::OxfordIiitPetSplit::Test,
			..Default::default()
		},
	)?;
	assert_eq!(dataset.len(), 3_669);
	assert_eq!(dataset.file_name(0)?, "Abyssinian_201.jpg");
	assert_eq!(dataset.species_at(0)?, 0);
	assert_eq!(dataset.head_bbox(0)?, [0.0; 4]);
	let cats = (0..dataset.len())
		.map(|row| dataset.species_at(row))
		.collect::<oa::Result<Vec<_>>>()?
		.iter()
		.filter(|&&species| species == 0)
		.count();
	assert_eq!(cats, 1_183);
	Ok(())
}
