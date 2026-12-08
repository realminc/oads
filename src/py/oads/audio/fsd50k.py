"""FSD50K Freesound sound-event corpus.

The FSD50K audio split archives, ground_truth, and metadata members
are materialized through `oads.pack` under fsd50k/1.0.0. First load
concatenates each split-archive family and streams it to land
`extracted/wav/<split>/<fname>.wav`, with an `index.csv` joining
each clip to its split (0 = train, 1 = val, 2 = eval), per-clip
license index, channel count, sample rate, sample count, and AudioSet
labels. The supervised pair is a lazily decoded [C, T] f32 waveform
-> the split index.

FSD50K is mixed-license per clip (~85% CC0/CC-BY): `licenses` is the
column a commercial-clean pool filters on; `tags()` returns the
AudioSet ontology labels for one clip. Licensed per-clip under mixed
CC terms.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("fsd50k")


class Fsd50k:
	"""Lazy [C, T] WAV waveforms + [N] splits/licenses/lengths."""

	def __init__(
		self,
		splits: "oa.Matrix",
		licenses: "oa.Matrix",
		lengths: "oa.Matrix",
		clips: list,
		license_names: list,
		wav_dir: Path,
		engine: "oa.Runtime",
	):
		self._splits = splits
		self._licenses = licenses
		self._lengths = lengths
		self._clips = clips
		self._license_names = license_names
		self._wav_dir = wav_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "Fsd50k":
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
		with open(extracted / "licenses.txt") as handle:
			license_names = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["splits"], resolved),
			matrix(fields["licenses"], resolved),
			matrix(fields["lengths"], resolved),
			clips,
			license_names,
			extracted / "wav",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def splits(self) -> "oa.Matrix":
		"""[N] f32 split indices: 0 = train, 1 = val, 2 = eval."""
		return self._splits

	@property
	def licenses(self) -> "oa.Matrix":
		"""[N] f32 per-clip license indices into `license_names`."""
		return self._licenses

	@property
	def license_names(self) -> list:
		"""License names ordered by license index."""
		return self._license_names

	@property
	def lengths(self) -> "oa.Matrix":
		"""[N] f32 clip sample counts."""
		return self._lengths

	def clip_id(self, index: int) -> str:
		"""<split>/<fname> clip id for one row."""
		return self._clips[index]

	def tags(self, index: int) -> list:
		"""AudioSet ontology labels for clip `index`."""
		extracted = self._wav_dir.parent
		with open(extracted / "index.csv", newline="") as handle:
			for row, record in enumerate(csv.reader(handle)):
				if row == index:
					return record[6].split("|")
		raise IndexError(index)

	def waveform(self, index: int) -> "oa.Matrix":
		"""Lazily decode clip `index` to a [C, T] f32 waveform."""
		return self.get_item(index)

	def get_item(self, index: int) -> "oa.Matrix":
		"""Lazily decode clip `index` to a [C, T] f32 waveform."""
		audio = oa.audio.decode_file(
			str(self._wav_dir / f"{self._clips[index]}.wav"),
			self._engine,
		)
		return audio.as_matrix()

	def get_sample(self, index: int):
		"""(waveform, split index) pair for one clip."""
		return self.get_item(index), (
			self._splits.slice(0, index, index + 1).reshape([1])
		)
