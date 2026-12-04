//! TensorFlow `flower_photos` as a lazy [`oa::data::Dataset`].
//!
//! `flower_photos.tgz` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under `tf_flowers/3.0.1`
//! and its `flower_photos/{daisy,dandelion,roses,sunflowers,tulips}`
//! members extract once to `<pack>/extracted/` for reuse. Only the `[N]`
//! F32 label matrix is resident; [`oa::data::Dataset::get_item`] lazily
//! decodes one `[1, 3, H, W]` F32 NCHW image through [`oa::image`].
//! The corpus ships no official split — partition with
//! [`oa::data::random_split`], or set a uniform `size` and collate.

#[path = "tf_flowers.gen.rs"]
mod generated;

pub(crate) use generated::TF_FLOWERS_PACK;
pub use generated::{CLASSES, TfFlowers, TfFlowersConfig};
