"""Free Spoken Digit Dataset v1.0.9 with 8 kHz mono PCM and digit labels."""

from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import MatrixDataset, matrix


class SpokenDigit(MatrixDataset):
	"""Padded waveforms, original sample counts, and source filenames."""

	PACK = _native.pack_manifest("spoken_digit")
	SAMPLE_RATE = 8000

	@classmethod
	def load(cls, engine=None, cache_dir=None, progress=True):
		"""Load all clips in the TFDS training split."""
		fields = _native.load(
			cls.PACK["name"],
			cache_dir=str(Path(cache_dir)) if cache_dir else None,
			progress=resolve(progress),
		)
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["waveforms"], resolved),
			matrix(fields["labels"], resolved),
			matrix(fields["lengths"], resolved),
			fields["text"].splitlines(),
		)

	def __init__(self, waveforms, labels, lengths, filenames):
		super().__init__(waveforms, labels, "train")
		self._lengths = lengths
		self._filenames = tuple(filenames)

	@property
	def waveforms(self):
		return self.x

	@property
	def lengths(self):
		return self._lengths

	@property
	def filenames(self):
		return self._filenames
