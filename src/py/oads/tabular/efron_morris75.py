"""Efron & Morris 1975 batting table (pymc-examples mirror).

`efron-morris-75-data.tsv` is materialized through `oads.pack` under
`efron_morris75/1.0.0`. The pack carries the eighteen players' eight
numeric fields in one [18, 8] f32 matrix (the TFDS field order) and each
player's `"FirstName LastName"` as host metadata. `get_item` returns one
[8] f32 row; there are no labels.
"""

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("efron_morris75")

FIELDS = (
	"At-Bats",
	"Hits",
	"BattingAverage",
	"RemainingAt-Bats",
	"RemainingAverage",
	"SeasonAt-Bats",
	"SeasonHits",
	"SeasonAverage",
)


class EfronMorris75:
	"""[18, 8] f32 numeric table + `"FirstName LastName"` per row."""

	def __init__(self, features: "oa.Matrix", names: list):
		self._features = features
		self._names = tuple(names)

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "EfronMorris75":
		"""Fetch, verify, decode, and upload all 18 rows.

		progress=True renders the download bar; a callable receives
		(file, fetched, total) samples instead.
		"""
		fields = _native.load(
			PACK["name"],
			split="train",
			cache_dir=str(cache_dir) if cache_dir else None,
			progress=resolve(progress),
		)
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["features"], resolved),
			fields["text"].splitlines(),
		)

	def __len__(self) -> int:
		return len(self._names)

	@property
	def features(self) -> "oa.Matrix":
		"""Full [18, 8] f32 numeric matrix; column order is `FIELDS`."""
		return self._features

	@property
	def names(self) -> tuple:
		"""`"FirstName LastName"` per row in feature order."""
		return self._names

	def get_item(self, index: int) -> "oa.Matrix":
		"""One [8] f32 field row in `FIELDS` order."""
		return self._features.slice(0, index, index + 1)

	def get_sample(self, index: int):
		"""Single field row; there are no labels."""
		return self.get_item(index), None
