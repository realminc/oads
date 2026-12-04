"""UCI white Wine Quality. features is [4898, 11] f32 and labels holds the original quality scores on a 0–10 scale. The pack has no official splits."""

from pathlib import Path

from .. import _native
from .._progress import resolve
from ..dataset import MatrixDataset, matrix


class WineQualityWhite(MatrixDataset):
	PACK = _native.pack_manifest("wine_quality_white")
	FEATURE = "features"

	@classmethod
	def load(cls, engine=None, cache_dir=None, normalize: bool = True, progress=True):
		"""Fetch, verify, decode, and upload the full dataset. normalize scales feature columns only.
		"""
		fields = _native.load(
			cls.PACK["name"],
			# The pack carries one unsplit set; the native split argument
			# only accepts train/test and is ignored for this loader.
			split="train",
			normalize=normalize,
			cache_dir=str(Path(cache_dir)) if cache_dir else None,
			progress=resolve(progress),
		)
		return cls(
			matrix(fields[cls.FEATURE], engine),
			matrix(fields[cls.LABEL], engine),
			"all",
		)

	@property
	def features(self):
		"""Full [4898, 11] f32 feature matrix."""
		return self.x
