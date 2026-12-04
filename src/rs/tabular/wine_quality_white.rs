//! UCI Wine Quality white variant with one unsplit set.

#[path = "wine_quality_white.gen.rs"]
mod generated;

pub(crate) use generated::WINE_QUALITY_WHITE_PACK;
pub use generated::WineQualityWhiteConfig;
use generated::{FEATURE_COUNT, ROW_COUNT};

super::wine_quality::loader!(
	WineQualityWhite,
	WineQualityWhiteConfig,
	WINE_QUALITY_WHITE_PACK
);
