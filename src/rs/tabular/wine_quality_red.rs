//! UCI Wine Quality red variant with one unsplit set.

#[path = "wine_quality_red.gen.rs"]
mod generated;

pub(crate) use generated::WINE_QUALITY_RED_PACK;
pub use generated::WineQualityRedConfig;
use generated::{FEATURE_COUNT, ROW_COUNT};

super::wine_quality::loader!(WineQualityRed, WineQualityRedConfig, WINE_QUALITY_RED_PACK);
