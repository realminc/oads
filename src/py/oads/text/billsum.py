"""BillSum v3 with UTF-8 text, summary, and title preserved."""

import json
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve


class BillSum:
	"""Host records with lazy U8 device samples."""

	PACK = _native.pack_manifest("billsum")

	@classmethod
	def load(cls, engine=None, split="train", cache_dir=None, count=None, progress=True):
		"""Load the train, test, or ca_test split, optionally limited to count rows."""
		if split not in ("train", "test", "ca_test"):
			raise ValueError("BillSum split must be train, test, or ca_test")
		fields = _native.load(
			cls.PACK["name"],
			split="validation" if split == "ca_test" else split,
			count=count,
			cache_dir=str(Path(cache_dir)) if cache_dir is not None else None,
			progress=resolve(progress),
		)
		runtime = engine if engine is not None else oa.Runtime.current()
		return cls(json.loads(fields["text"]), runtime, split)

	def __init__(self, records, runtime, split):
		self._records = records
		self._runtime = runtime
		self._split = split

	@property
	def split(self):
		"""Name of the selected official split."""
		return self._split

	def __len__(self):
		return len(self._records)

	def record(self, index):
		"""Return a copy of the original text, summary, and title fields."""
		return self._records[index].copy()

	def get_item(self, index):
		"""Upload the original bill text as a 1-D U8 matrix."""
		text = self._records[index]["text"].encode("utf-8")
		return oa.Matrix.new_from_u8([len(text)], text, self._runtime)

	def get_sample(self, index):
		"""Upload the original text and summary as 1-D U8 matrices."""
		summary = self._records[index]["summary"].encode("utf-8")
		return self.get_item(index), oa.Matrix.new_from_u8([len(summary)], summary, self._runtime)
