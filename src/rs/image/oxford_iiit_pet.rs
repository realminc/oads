//! Oxford-IIIT pet breeds as a lazy [`oa::data::Dataset`].
//!
//! `images.tar.gz` and `annotations.tar.gz` are materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `oxford_iiit_pet/3.2.0` and extract once to `<pack>/extracted/` for
//! reuse. Only the `[N]` F32 label matrix is resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[3, H, W]` F32
//! NCHW image through [`oa::image`], resized to `config.size` when set.
//!
//! Sample ordering, split membership, and labels follow the upstream
//! annotation lists, matching the TFDS `oxford_iiit_pet` builder:
//! `Train` reads `annotations/trainval.txt` (3,680 images) and `Test`
//! reads `annotations/test.txt` (3,669). Label `k` is upstream class id
//! `k + 1` and indexes the canonical [`NAMES`] table TFDS publishes.
//! [`OxfordIiitPet::species_at`], [`OxfordIiitPet::file_name`],
//! [`OxfordIiitPet::trimap`], and [`OxfordIiitPet::head_bbox`] expose
//! the remaining TFDS 4.0.0 fields. Twelve members ship PNG or
//! alpha-channel bytes under a `.jpg` name (the TFDS `_CORRUPT_SAMPLES`
//! list); [`oa::image`] detects codecs by content, so they decode
//! without the TFDS re-encoding pass.

use std::path::{Path, PathBuf};

use oa::image::{Image, ImageFormat};
use oa::{Error, Result};

use crate::image::folder::{self, ImageIndex};

#[path = "oxford_iiit_pet.gen.rs"]
mod generated;

pub(crate) use generated::OXFORD_IIIT_PET_PACK;
pub use generated::{OxfordIiitPet, OxfordIiitPetConfig, OxfordIiitPetSplit};

/// Breed names in label order (upstream class id order, shared by TFDS
/// `oxford_iiit_pet`). Capitalized names are cat breeds.
pub const NAMES: [&str; 37] = [
	"Abyssinian",
	"american_bulldog",
	"american_pit_bull_terrier",
	"basset_hound",
	"beagle",
	"Bengal",
	"Birman",
	"Bombay",
	"boxer",
	"British_Shorthair",
	"chihuahua",
	"Egyptian_Mau",
	"english_cocker_spaniel",
	"english_setter",
	"german_shorthaired",
	"great_pyrenees",
	"havanese",
	"japanese_chin",
	"keeshond",
	"leonberger",
	"Maine_Coon",
	"miniature_pinscher",
	"newfoundland",
	"Persian",
	"pomeranian",
	"pug",
	"Ragdoll",
	"Russian_Blue",
	"saint_bernard",
	"samoyed",
	"scottish_terrier",
	"shiba_inu",
	"Siamese",
	"Sphynx",
	"staffordshire_bull_terrier",
	"wheaten_terrier",
	"yorkshire_terrier",
];

/// Species per breed label in TFDS `_SPECIES_CLASSES` order: 0 is Cat,
/// 1 is Dog. Breed determines species one-to-one.
pub const SPECIES: [u8; 37] = [
	0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1,
	0, 0, 1, 1, 1,
];

/// Index the official split list: `<name> <class> <species> <breed>`
/// rows in upstream file order. The label is the 0-based class id into
/// [`NAMES`]; image paths resolve to `<root>/<name>.jpg`.
fn index(root: &Path, config: &OxfordIiitPetConfig) -> Result<ImageIndex> {
	let extracted = root
		.parent()
		.ok_or_else(|| Error::internal("oxford_iiit_pet index root has no extracted parent"))?;
	let annotations = ensure_annotations(extracted)?;
	let list = match config.split {
		OxfordIiitPetSplit::Train => "trainval.txt",
		OxfordIiitPetSplit::Test => "test.txt",
	};
	let text = std::fs::read_to_string(annotations.join(list))
		.map_err(|error| Error::io("read oxford_iiit_pet split list", error))?;
	let mut paths = Vec::new();
	let mut labels = Vec::new();
	for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
		let mut fields = line.split_whitespace();
		let name = fields
			.next()
			.ok_or_else(|| Error::data_loss(format!("oxford_iiit_pet {list} row misses a name")))?;
		let class = fields
			.next()
			.and_then(|value| value.parse::<u16>().ok())
			.filter(|&class| (1..=37).contains(&class))
			.ok_or_else(|| {
				Error::data_loss(format!(
					"oxford_iiit_pet {list} row for {name} has a bad class id"
				))
			})? - 1;
		let image = root.join(format!("{name}.jpg"));
		if !image.is_file() {
			return Err(Error::data_loss(format!(
				"oxford_iiit_pet image {} is missing from the extracted pack",
				image.display()
			)));
		}
		paths.push(image);
		labels.push(class);
	}
	Ok(ImageIndex {
		paths,
		labels,
		classes: NAMES.iter().map(|name| (*name).to_owned()).collect(),
	})
}

/// Extract `annotations.tar.gz` beside the generated image extraction
/// when an early pack cache predates the annotation member. Fresh
/// caches extract both members in one pass; this fallback only fires
/// when the split lists are absent.
fn ensure_annotations(extracted: &Path) -> Result<PathBuf> {
	let annotations = extracted.join("annotations");
	let complete = annotations.join("trainval.txt").is_file()
		&& annotations.join("test.txt").is_file()
		&& annotations.join("trimaps").is_dir()
		&& annotations.join("xmls").is_dir();
	if complete {
		return Ok(annotations);
	}
	let pack_dir = extracted
		.parent()
		.ok_or_else(|| Error::internal("oxford_iiit_pet extracted root has no pack dir"))?;
	folder::extract_images(&pack_dir.join("annotations.tar.gz"), extracted)?;
	if !annotations.join("trainval.txt").is_file() {
		return Err(Error::data_loss(
			"oxford_iiit_pet annotations.tar.gz extraction did not produce trainval.txt",
		));
	}
	Ok(annotations)
}

/// Read one PASCAL-format `<bndbox>` plus the pixel extent from a pet
/// annotation XML, returning normalized `[ymin, xmin, ymax, xmax]`.
fn read_head_bbox(path: &Path) -> Result<[f32; 4]> {
	let text =
		std::fs::read_to_string(path).map_err(|error| Error::io("read pet annotation xml", error))?;
	let width = xml_number(&text, "width")?;
	let height = xml_number(&text, "height")?;
	if width <= 0.0 || height <= 0.0 {
		return Err(Error::data_loss(format!(
			"pet annotation {} has a non-positive extent",
			path.display()
		)));
	}
	Ok([
		xml_number(&text, "ymin")? / height,
		xml_number(&text, "xmin")? / width,
		xml_number(&text, "ymax")? / height,
		xml_number(&text, "xmax")? / width,
	])
}

fn xml_number(text: &str, name: &str) -> Result<f32> {
	let open = format!("<{name}>");
	let close = format!("</{name}>");
	let start = text
		.find(&open)
		.ok_or_else(|| Error::data_loss(format!("pet annotation misses <{name}>")))?
		+ open.len();
	let end = text[start..]
		.find(&close)
		.ok_or_else(|| Error::data_loss(format!("pet annotation <{name}> is unclosed")))?
		+ start;
	text[start..end]
		.trim()
		.parse()
		.map_err(|_| Error::data_loss(format!("pet annotation <{name}> is not a number")))
}

impl OxfordIiitPet {
	/// Breed stem for row `index`, without the trailing `_<ordinal>`
	/// or the `.jpg` extension.
	fn stem(&self, index: i64) -> Result<String> {
		let stem = self
			.path(index)?
			.file_stem()
			.and_then(|stem| stem.to_str())
			.ok_or_else(|| Error::internal("oxford_iiit_pet path escapes UTF-8"))?;
		Ok(stem.to_owned())
	}

	/// Annotation directory parallel to the image tree for row `index`.
	fn annotations_dir(&self, index: i64) -> Result<PathBuf> {
		let images = self
			.path(index)?
			.parent()
			.ok_or_else(|| Error::internal("oxford_iiit_pet image path has no parent"))?;
		let extracted = images
			.parent()
			.ok_or_else(|| Error::internal("oxford_iiit_pet image tree has no extracted root"))?;
		Ok(extracted.join("annotations"))
	}

	/// `<stem>.jpg` filename for row `index`, matching the TFDS
	/// `file_name` field.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside the dataset.
	pub fn file_name(&self, index: i64) -> Result<String> {
		Ok(format!("{}.jpg", self.stem(index)?))
	}

	/// Species for row `index` in TFDS `_SPECIES_CLASSES` order: 0 is
	/// Cat, 1 is Dog. Breed determines species one-to-one.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside the dataset and
	/// `data_loss` when the breed stem is not in the canonical table.
	pub fn species_at(&self, index: i64) -> Result<u8> {
		let stem = self.stem(index)?;
		let breed = stem
			.rsplit_once('_')
			.map(|(breed, _)| breed)
			.unwrap_or(&stem);
		let label = NAMES
			.iter()
			.position(|name| *name == breed)
			.ok_or_else(|| {
				Error::data_loss(format!("pet breed stem {breed} is not a canonical breed"))
			})?;
		Ok(SPECIES[label])
	}

	/// Lazily decode the trimap for row `index` to a `[1, 1, H, W]` F32
	/// image on the owning engine at its native size. Pixels carry the
	/// upstream annotations in OA's canonical `1/255` unit scaling;
	/// exact trimap indices recover with `round(value * 255)` — 1 is
	/// foreground, 2 background, 3 not classified.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index and the
	/// [`oa::image`] decode errors for the member.
	pub fn trimap(&self, index: i64) -> Result<Image> {
		let stem = self.stem(index)?;
		let path = self
			.annotations_dir(index)?
			.join("trimaps")
			.join(format!("{stem}.png"));
		oa::image::decode_file_on(&self.engine, &path, ImageFormat::Gray)
	}

	/// Normalized `[ymin, xmin, ymax, xmax]` head box for row `index`,
	/// matching the TFDS `head_bbox` field. Rows without an annotation
	/// XML — every test row and nine train rows — return zeros.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index, I/O errors for
	/// a present-but-unreadable XML, and `data_loss` for malformed
	/// annotations.
	pub fn head_bbox(&self, index: i64) -> Result<[f32; 4]> {
		let stem = self.stem(index)?;
		let path = self
			.annotations_dir(index)?
			.join("xmls")
			.join(format!("{stem}.xml"));
		if !path.is_file() {
			return Ok([0.0; 4]);
		}
		read_head_bbox(&path)
	}
}
