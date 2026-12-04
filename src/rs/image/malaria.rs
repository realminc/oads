//! NIH malaria cell images as a lazy [`oa::data::Dataset`].
//!
//! `cell_images.zip` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under `malaria/1.0.0`
//! and its `cell_images/{Parasitized,Uninfected}` members extract once
//! to `<pack>/extracted/` for reuse (27,558 PNGs; two `Thumbs.db`
//! artifacts are skipped by the image-extension filter). Only the `[N]`
//! F32 label matrix is resident; [`oa::data::Dataset::get_item`] lazily
//! decodes one `[1, 3, H, W]` F32 NCHW image through [`oa::image`].
//! The corpus ships no official split — partition with
//! [`oa::data::random_split`], or set a uniform `size` and collate.

#[path = "malaria.gen.rs"]
mod generated;

pub(crate) use generated::MALARIA_PACK;
pub use generated::{CLASSES, Malaria, MalariaConfig};
