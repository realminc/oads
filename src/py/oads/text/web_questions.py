"""WebQuestions semantic-parsing QA (Berant et al., EMNLP 2013).

`webquestions.{train,test}` CodaLab JSON-array members materialize
through `oads.pack` under `web_questions/1.0.0` and decode to `[N, K_i]`
f32 byte matrices over `utterance`, `targetValue` (the Freebase answer
s-expression), and `url`. The pack is unlabeled. `get_item` returns the
`[1, sum(K_i)]` end-to-end field row.
"""

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("web_questions")
FIELDS = ["utterance", "targetValue", "url"]


class WebQuestions:
	"""WebQuestions 3-field text matrices; unlabeled."""

	def __init__(self, fields):
		self._fields = fields

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		split: str = "train",
		cache_dir=None,
		progress=True,
	) -> "WebQuestions":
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
		return cls([matrix(fields[name], engine) for name in FIELDS])

	def __len__(self) -> int:
		return self._fields[0].shape[0]

	@property
	def utterance(self) -> "oa.Matrix":
		"""[N, K] f32 `utterance` field, zero-padded."""
		return self._fields[0]

	@property
	def target_value(self) -> "oa.Matrix":
		"""[N, K] f32 `targetValue` field (answer s-expression)."""
		return self._fields[1]

	@property
	def url(self) -> "oa.Matrix":
		"""[N, K] f32 `url` field, zero-padded."""
		return self._fields[2]

	def get_item(self, index: int) -> "oa.Matrix":
		"""[1, sum(K_i)] end-to-end field row for one sample."""
		import oa.matrix

		rows = [field.slice(0, index, index + 1) for field in self._fields]
		return oa.matrix.concat(rows, 1)

	def get_sample(self, index: int):
		"""Text row; the pack carries no labels."""
		return self.get_item(index), None
