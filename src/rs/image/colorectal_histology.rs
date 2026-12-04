//! Kather colorectal histology texture tiles as a lazy
//! [`oa::data::Dataset`].
//!
//! `Kather_texture_2016_image_tiles_5000.zip` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `colorectal_histology/2.0.0` and its
//! `Kather_texture_2016_image_tiles_5000/0{1..8}_*` class members
//! extract once to `<pack>/extracted/` for reuse (5,000 TIFFs, 625 per
//! class). Only the `[N]` F32 label matrix is resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, 3, H, W]`
//! F32 NCHW image through [`oa::image`]. The corpus ships no official
//! split — partition with [`oa::data::random_split`], or set a uniform
//! `size` and collate.

#[path = "colorectal_histology.gen.rs"]
mod generated;

pub(crate) use generated::COLORECTAL_HISTOLOGY_PACK;
pub use generated::{CLASSES, ColorectalHistology, ColorectalHistologyConfig};
