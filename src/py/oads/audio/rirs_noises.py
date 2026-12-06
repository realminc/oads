"""OpenSLR SLR28 room impulse responses and noises (Ko et al. 2017).

rirs_noises.zip is materialized through `oads.pack` under
rirs_noises/1.0.0 and its clips extract once to
`<pack>/extracted/wav/<member-path>` for reuse, with an `index.csv`
joining each member to its collection kind and sample count. The
supervised pair is a lazily decoded [1, T] f32 mono WAV waveform at
16,000 Hz -> the collection index into `kind_names`
(`pointsource_noises`, `real_rirs_isotropic_noises`,
`simulated_rirs`).

The corpus carries no official split; `kinds` carries the collection
membership a consumer partitions on. Licensed Apache-2.0.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("rirs_noises")

SAMPLE_RATE = 16000


class RirsNoises:
	"""Lazy [1, T] WAV waveforms + [N] kinds/lengths."""

	def __init__(
		self,
		kinds: "oa.Matrix",
		lengths: "oa.Matrix",
		clips: list,
		kind_names: list,
		wav_dir: Path,
		engine: "oa.Runtime",
	):
		self._kinds = kinds
		self._lengths = lengths
		self._clips = clips
		self._kind_names = kind_names
		self._wav_dir = wav_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "RirsNoises":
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
		with open(extracted / "kinds.txt") as handle:
			kind_names = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["kinds"], resolved),
			matrix(fields["lengths"], resolved),
			clips,
			kind_names,
			extracted / "wav",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def kinds(self) -> "oa.Matrix":
		"""[N] f32 collection indices into `kind_names`."""
		return self._kinds

	@property
	def kind_names(self) -> list:
		"""Collection names in index order."""
		return self._kind_names

	@property
	def lengths(self) -> "oa.Matrix":
		"""[N] f32 clip sample counts at SAMPLE_RATE."""
		return self._lengths

	def clip_id(self, index: int) -> str:
		"""Member-relative clip id for one row."""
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
