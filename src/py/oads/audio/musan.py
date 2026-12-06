"""MUSAN music/speech/noise corpus (Snyder, Chen, Povey 2015).

musan.tar.gz is materialized through `oads.pack` under musan/1.0.0 and
its clips extract once to `<pack>/extracted/wav/<kind>/<source>/` for
reuse, with an `index.csv` joining each clip to its partition kind
(0 = music, 1 = noise, 2 = speech), provider source index, and sample
count. The supervised pair is a lazily decoded [1, T] f32 mono WAV
waveform at 16,000 Hz -> the kind index.

The corpus carries no official split; `kinds`/`sources` carry the
membership a consumer partitions on — for example holding an entire
noise source out for unseen-noise evaluation. Licensed CC BY 4.0.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("musan")

SAMPLE_RATE = 16000


class Musan:
	"""Lazy [1, T] WAV waveforms + [N] kinds/sources/lengths."""

	def __init__(
		self,
		kinds: "oa.Matrix",
		sources: "oa.Matrix",
		lengths: "oa.Matrix",
		clips: list,
		source_names: list,
		wav_dir: Path,
		engine: "oa.Runtime",
	):
		self._kinds = kinds
		self._sources = sources
		self._lengths = lengths
		self._clips = clips
		self._source_names = source_names
		self._wav_dir = wav_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "Musan":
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
		with open(extracted / "sources.txt") as handle:
			source_names = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["kinds"], resolved),
			matrix(fields["sources"], resolved),
			matrix(fields["lengths"], resolved),
			clips,
			source_names,
			extracted / "wav",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def kinds(self) -> "oa.Matrix":
		"""[N] f32 partition indices: 0 = music, 1 = noise, 2 = speech."""
		return self._kinds

	@property
	def sources(self) -> "oa.Matrix":
		"""[N] f32 provider indices into `source_names`."""
		return self._sources

	@property
	def source_names(self) -> list:
		"""Provider subdirectory names ordered by source index."""
		return self._source_names

	@property
	def lengths(self) -> "oa.Matrix":
		"""[N] f32 clip sample counts at SAMPLE_RATE."""
		return self._lengths

	def clip_id(self, index: int) -> str:
		"""<kind>/<source>/<name> clip id for one row."""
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
		"""(waveform, kind index) pair for one clip."""
		return self.get_item(index), (
			self._kinds.slice(0, index, index + 1).reshape([1])
		)
