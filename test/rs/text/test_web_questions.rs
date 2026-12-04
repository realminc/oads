//! Device-side web_questions contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached web_questions pack"]
fn web_questions_decodes_qa_fields() -> oa::Result<()> {
	use oads::text::web_questions::{WebQuestions, WebQuestionsConfig, WebQuestionsSplit};
	let engine = engine()?;

	let train = WebQuestions::load_on(
		&engine,
		&WebQuestionsConfig {
			split: WebQuestionsSplit::Train,
			..WebQuestionsConfig::default()
		},
	)?;
	assert_eq!(train.len(), 3778);
	assert_eq!(train.split(), WebQuestionsSplit::Train);
	assert_eq!(train.utterance()?.shape()[0], 3778);
	assert_eq!(train.target_value()?.shape()[0], 3778);
	assert_eq!(train.url()?.shape()[0], 3778);

	// First train row: "what is the name of justin bieber brother?"
	let utterance = train.utterance()?.read_f32()?;
	let text: String = utterance[..42].iter().map(|b| *b as u8 as char).collect();
	assert_eq!(text, "what is the name of justin bieber brother?");

	let item = train.get_item(0)?;
	assert_eq!(item.shape()[0], 1);
	assert_eq!(
		item.shape()[1],
		train.utterance()?.shape()[1] + train.target_value()?.shape()[1] + train.url()?.shape()[1]
	);
	assert!(train.get_sample(0)?.y.is_none());

	let test = WebQuestions::load_on(
		&engine,
		&WebQuestionsConfig {
			split: WebQuestionsSplit::Test,
			..WebQuestionsConfig::default()
		},
	)?;
	assert_eq!(test.len(), 2032);
	Ok(())
}
