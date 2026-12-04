//! BCCD blood-cell detection as a lazy [`oa::data::Dataset`].
//!
//! `BCCD_Dataset-1.0.zip` extracts through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under `bccd/1.0.0`.
//! `ImageSets/Main/{train,test}.txt` supplies the official id list; each
//! id resolves to `JPEGImages/{id}.jpg` plus `Annotations/{id}.xml` in
//! VOC layout, parsed by the shared [`voc2007`](crate::image::voc2007)
//! annotation decoder into `[xmin, ymin, xmax, ymax, class]` rows in
//! native pixels. Only the `[T, 5]` F32 box matrix is resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[3, H, W]` image.

use std::path::Path;

use oa::{Error, Result};

use crate::image::folder::DetectionIndex;
use crate::image::voc2007;

#[path = "bccd.gen.rs"]
mod generated;

pub(crate) use generated::BCCD_PACK;
pub use generated::{Bccd, BccdConfig, BccdSplit};

/// Index `root` (the extracted `BCCD_Dataset-1.0/BCCD` tree): the split
/// id list drives path order; every `Annotations/{id}.xml` contributes
/// its object boxes. Classes sort alphabetically — Platelets, RBC, WBC.
fn index(root: &Path, config: &BccdConfig) -> Result<DetectionIndex> {
	let list = match config.split {
		BccdSplit::Train => "train",
		BccdSplit::Test => "test",
	};
	let ids = std::fs::read_to_string(root.join("ImageSets/Main").join(format!("{list}.txt")))
		.map_err(|error| Error::io("read bccd split list", error))?;
	let mut paths = Vec::new();
	let mut annotations = Vec::new();
	for id in ids.lines().map(str::trim).filter(|line| !line.is_empty()) {
		paths.push(root.join("JPEGImages").join(format!("{id}.jpg")));
		annotations.push(root.join("Annotations").join(format!("{id}.xml")));
	}
	let mut classes = Vec::new();
	let mut boxes = Vec::new();
	let mut box_lengths = Vec::with_capacity(annotations.len());
	for annotation in &annotations {
		let text = std::fs::read_to_string(annotation)
			.map_err(|error| Error::io("read bccd annotation", error))?;
		let before = boxes.len();
		voc2007::parse_annotation(&text, &mut classes, &mut boxes)?;
		box_lengths.push(u32::try_from(boxes.len() - before).unwrap_or(u32::MAX));
	}
	let mut sorted = classes.clone();
	sorted.sort();
	let remap = classes
		.iter()
		.map(|name| sorted.iter().position(|class| class == name).unwrap_or(0))
		.collect::<Vec<_>>();
	for row in &mut boxes {
		row[4] = remap[row[4] as usize] as f32;
	}
	Ok(DetectionIndex {
		paths,
		boxes,
		box_lengths,
		classes: sorted,
	})
}
