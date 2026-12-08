"""MUSDB18 music source separation corpus.

musdb18hq.zip is materialized through `oads.pack` under musdb18/1.0.0
and its stems extract once to `<pack>/extracted/wav/<split>/<track>/`
for reuse, with an `index.csv` joining each track to its official
split and sample count. The supervised pair is a lazily decoded
[2, T] f32 stereo `mixture` waveform at 44,100 Hz -> the split
index (0 = train, 1 = test); `stem()` decodes an individual source
(drums/bass/other/vocals) for separation targets.

Licensed CC BY-NC-SA 4.0 — non-commercial research only.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("musdb18")

SAMPLE_RATE = 44100
STEMS = ["mixture", "drums", "bass", "other", "vocals"]


class Musdb18:
	"""Lazy [2, T] stereo waveforms + [N] splits/lengths."""

	def __init__(
		self,
		splits: "oa.Matrix",
		lengths: "oa.Matrix",
		tracks: list,
		wav_dir: Path,
		engine: "oa.Runtime",
	):
		self._splits = splits
		self._lengths = lengths
		self._tracks = tracks
		self._wav_dir = wav_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "Musdb18":
		"""Fetch, verify, extract, and index the pack.

		Stems stay in the extracted cache and decode lazily per
		track. progress=True renders the download bar; a callable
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
			tracks = [row[0] for row in csv.reader(handle)]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["splits"], resolved),
			matrix(fields["lengths"], resolved),
			tracks,
			extracted / "wav",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._tracks)

	@property
	def splits(self) -> "oa.Matrix":
		"""[N] f32 split indices: 0 = train, 1 = test."""
		return self._splits

	@property
	def lengths(self) -> "oa.Matrix":
		"""[N] f32 track sample counts at SAMPLE_RATE."""
		return self._lengths

	@property
	def stem_names(self) -> list:
		"""Stem names: mixture, drums, bass, other, vocals."""
		return list(STEMS)

	def track_id(self, index: int) -> str:
		"""<split>/<track> id for one row."""
		return self._tracks[index]

	def waveform(self, index: int) -> "oa.Matrix":
		"""Lazily decode the `mixture` stem of track `index`."""
		return self.get_item(index)

	def stem(self, index: int, name: str) -> "oa.Matrix":
		"""Lazily decode stem `name` of track `index` to [2, T]."""
		if name not in STEMS:
			raise ValueError(f"musdb18 stem {name!r} is not one of {STEMS}")
		audio = oa.audio.decode_file(
			str(self._wav_dir / self._tracks[index] / f"{name}.wav"),
			self._engine,
		)
		return audio.as_matrix()

	def get_item(self, index: int) -> "oa.Matrix":
		"""Lazily decode the `mixture` stem of track `index`."""
		return self.stem(index, "mixture")

	def get_sample(self, index: int):
		"""(mixture waveform, split index) pair for one track."""
		return self.get_item(index), (
			self._splits.slice(0, index, index + 1).reshape([1])
		)
