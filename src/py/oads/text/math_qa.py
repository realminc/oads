"""MathQA math word problems (AQUA-RAT, Amini et al. 2019).

`MathQA.zip` materializes through `oads.pack` under `math_qa/1.0.0`;
the selected split reads its `{train,dev,test}.json` member to
`[N, K_i]` f32 byte matrices over `problem`, `rationale`, `options`,
`annotated_formula`, `linear_formula`, `category` plus `labels` — the
`correct` option letter `a`..=`e` mapped to 0..=4. `get_item` returns
the `[1, sum(K_i)]` end-to-end field row.
"""

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("math_qa")
FIELDS = [
	"problem", "rationale", "options",
	"annotated_formula", "linear_formula", "category",
]
CLASSES = ["a", "b", "c", "d", "e"]


class MathQa:
	"""MathQA 6-field text matrices plus `labels`."""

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
	) -> "MathQa":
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
	def problem(self) -> "oa.Matrix":
		"""[N, K] f32 `problem` field, zero-padded."""
		return self._fields[0]

	@property
	def options(self) -> "oa.Matrix":
		"""[N, K] f32 `options` field, zero-padded."""
		return self._fields[2]

	@property
	def labels(self) -> "oa.Matrix | None":
		"""[N] f32 label matrix — `correct` letter `a`..=`e` as 0..=4."""
		return self._labels

	@property
	def classes(self) -> list:
		"""Class display names; label index `i` names `classes[i]`."""
		return CLASSES

	def get_item(self, index: int) -> "oa.Matrix":
		"""[1, sum(K_i)] end-to-end field row for one sample."""
		import oa.matrix

		rows = [field.slice(0, index, index + 1) for field in self._fields]
		return oa.matrix.concat(rows, 1)

	def get_sample(self, index: int):
		"""(text row, label) pair for one record."""
		label = (
			self._labels.slice(0, index, index + 1).reshape([1])
			if self._labels is not None
			else None
		)
		return self.get_item(index), label
