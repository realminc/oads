"""Definite Pronoun Resolution (Rahman & Ng, EMNLP 2012).

`{train,test}.c.txt` materialize through `oads.pack` under
`definite_pronoun_resolution/1.1.0` and decode to `[N, K_i]` f32 byte
matrices over `sentence`, `pronoun`, `candidate0`, `candidate1` plus
`labels` — the index (0/1) of the correct antecedent. `get_item`
returns the `[1, sum(K_i)]` end-to-end field row.
"""

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("definite_pronoun_resolution")
FIELDS = ["sentence", "pronoun", "candidate0", "candidate1"]
CLASSES = ["0", "1"]


class DefinitePronounResolution:
	"""DPR 4-field text matrices plus `labels`."""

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
	) -> "DefinitePronounResolution":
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
	def sentence(self) -> "oa.Matrix":
		"""[N, K] f32 `sentence` field, zero-padded."""
		return self._fields[0]

	@property
	def pronoun(self) -> "oa.Matrix":
		"""[N, K] f32 `pronoun` field, zero-padded."""
		return self._fields[1]

	@property
	def labels(self) -> "oa.Matrix | None":
		"""[N] f32 label matrix — index of the correct antecedent."""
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
