"""ESC-50 environmental sound classification (Piczak, ACM MM 2015).

The pinned GitHub archive (`ESC-50-33c8ce9.zip`) is materialized through
`oads.pack` under `esc50/1.0.0` and its 2,000 clips extract once to
`<pack>/extracted/wav/` for reuse, with an `index.csv` joining each clip
to its class target, official fold, ESC-10 flag, and sample count from
`meta/esc50.csv`. The supervised pair is a lazily decoded [1, T] f32
mono WAV waveform at 44,100 Hz -> the class index into `classes`.

The corpus carries no official split; `folds` carries the published
5-fold cross-validation assignment for `oa.data` partitioning.
Licensed CC BY-NC 3.0 — non-commercial research use only.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("esc50")

SAMPLE_RATE = 44100


class Esc50:
	"""Lazy [1, T] WAV waveforms + [N] labels/folds/esc10/lengths,
	2,000 clips over 50 classes."""

	def __init__(
		self,
		labels: "oa.Matrix",
		folds: "oa.Matrix",
		esc10: "oa.Matrix",
		lengths: "oa.Matrix",
		clips: list,
		classes: list,
		wav_dir: Path,
		engine: "oa.Runtime",
	):
		self._labels = labels
		self._folds = folds
		self._esc10 = esc10
		self._lengths = lengths
		self._clips = clips
		self._classes = classes
		self._wav_dir = wav_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "Esc50":
		"""Fetch, verify, extract, and index the pack.

		Waveforms stay in the extracted cache and decode lazily per
		sample. progress=True renders the download bar; a callable
		receives (file, fetched, total) samples instead.
		"""
		fields = _native.load(
			PACK["name"],
			split="train",
			cache_dir=str(Path(cache_dir)) if cache_dir else None,
			progress=resolve(progress),
		)
		root = Path(cache_dir) if cache_dir else Path(_native.data_root())
		extracted = root / PACK["name"] / PACK["version"] / "extracted"
		with open(extracted / "index.csv", newline="") as handle:
			clips = [row[0] for row in csv.reader(handle)]
		with open(extracted / "classes.txt") as handle:
			classes = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["labels"], resolved),
			matrix(fields["folds"], resolved),
			matrix(fields["esc10"], resolved),
			matrix(fields["lengths"], resolved),
			clips,
			classes,
			extracted / "wav",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def classes(self) -> list:
		"""The 50 class names ordered by target index."""
		return self._classes

	@property
	def labels(self) -> "oa.Matrix":
		"""[N] f32 class indices 0..=49 into `classes`."""
		return self._labels

	@property
	def folds(self) -> "oa.Matrix":
		"""[N] f32 fold assignments 1..=5 from `meta/esc50.csv`."""
		return self._folds

	@property
	def esc10(self) -> "oa.Matrix":
		"""[N] f32 ESC-10 subset flags (1.0 = in the 10-class subset)."""
		return self._esc10

	@property
	def lengths(self) -> "oa.Matrix":
		"""[N] f32 clip sample counts at SAMPLE_RATE."""
		return self._lengths

	def clip_id(self, index: int) -> str:
		"""Clip stem for one row."""
		return self._clips[index]

	def waveform(self, index: int) -> "oa.Matrix":
		"""Lazily decode clip `index` to a [1, T] f32 mono waveform."""
		return self.get_item(index)

	def get_item(self, index: int) -> "oa.Matrix":
		"""Lazily decode clip `index` to a [1, T] f32 mono waveform."""
		audio = oa.audio.decode_file(
			str(self._wav_dir / f"{self._clips[index]}.wav"),
			self._engine,
		)
		return audio.as_matrix()

	def get_sample(self, index: int):
		"""(waveform, class index) pair for one clip."""
		return self.get_item(index), (
			self._labels.slice(0, index, index + 1).reshape([1])
		)
