"""E2E NLG cleaned corpus (Dusek et al. 2019).

The `{train-fixed.no-ol,devel-fixed.no-ol,test-fixed}.csv` members
materialize through `oads.pack` under `e2e_cleaned/1.0.0` and decode to
`[N, K_i]` f32 byte matrices over `mr`, `ref`, `orig_mr` plus `labels` —
the `fixed` row-was-cleaned flag. `get_item` returns the
`[1, sum(K_i)]` end-to-end field row.
"""

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("e2e_cleaned")
FIELDS = ["mr", "ref", "orig_mr"]
CLASSES = ["0", "1"]


class E2eCleaned:
	"""E2E cleaned 3-field text matrices plus `fixed` flags."""

	def __init__(self, fields, labels):
		self._fields = fields
		self._labels = labels

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		split: str = "train",
		cache_dir=None,
		progress=True,
	) -> "E2eCleaned":
		"""Fetch, verify, and decode the selected split.

		progress=True renders the download bar; a callable receives
		(file, fetched, total) samples instead.
		"""
		fields = _native.load(
			PACK["name"],
			split=split,
			cache_dir=str(cache_dir) if cache_dir else None,
			progress=resolve(progress),
		)
		return cls(
			[matrix(fields[name], engine) for name in FIELDS],
			matrix(fields["labels"], engine) if "labels" in fields else None,
		)

	def __len__(self) -> int:
		return self._fields[0].shape[0]

	def field(self, index: int) -> "oa.Matrix":
		"""[N, K_i] f32 byte matrix for `FIELDS[index]`."""
		return self._fields[index]

	@property
	def mr(self) -> "oa.Matrix":
		"""[N, K] f32 `mr` meaning-representation field, zero-padded."""
		return self._fields[0]

	@property
	def reference(self) -> "oa.Matrix":
		"""[N, K] f32 `ref` cleaned-reference field, zero-padded."""
		return self._fields[1]

	@property
	def labels(self) -> "oa.Matrix | None":
		"""[N] f32 `fixed` flag matrix (1 = row was cleaned)."""
		return self._labels

	@property
	def classes(self) -> list:
		"""Fixed-flag display names; index `i` names `classes[i]`."""
		return CLASSES

	def get_item(self, index: int) -> "oa.Matrix":
		"""[1, sum(K_i)] end-to-end field row for one sample."""
		import oa.matrix

		rows = [field.slice(0, index, index + 1) for field in self._fields]
		return oa.matrix.concat(rows, 1)

	def get_sample(self, index: int):
		"""(text row, fixed flag) pair for one record."""
		label = (
			self._labels.slice(0, index, index + 1).reshape([1])
			if self._labels is not None
			else None
		)
		return self.get_item(index), label
