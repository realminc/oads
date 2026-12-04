"""Palmer Penguins processed feature table; see `oads.dataset.MatrixDataset`.

features is [334, 4] f32 (min-max normalized culmen length/depth,
flipper length, body mass) and labels is [334] f32 species indices
into SPECIES. The pack carries all 334 rows unsplit; partition with
oa.data.random_split.
"""

from pathlib import Path

from .. import _native
from .._progress import resolve
from ..dataset import MatrixDataset, matrix


class Penguins(MatrixDataset):
	PACK = _native.pack_manifest("penguins")
	FEATURE = "features"
	SPECIES = ("Adelie", "Chinstrap", "Gentoo")

	@classmethod
	def load(cls, engine=None, cache_dir=None, normalize: bool = True, progress=True):
		"""Fetch, verify, decode, and upload all 334 rows.

progress=True renders the download bar.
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
		"""Full [334, 4] f32 feature matrix; alias of `x`."""
		return self.x
