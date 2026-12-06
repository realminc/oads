"""VoiceBank+DEMAND paired noisy/clean speech corpus.

The four Edinburgh DataShare zips are materialized through `oads.pack`
under voicebank_demand/1.0.0 and their clips extract once to
`<pack>/extracted/{clean,noisy}/{train,test}/` for reuse, with an
`index.csv` joining each pair to its upstream split (0 = train,
1 = test), speaker index, and sample count. The supervised pair is a
lazily decoded noisy [1, T] f32 mono WAV waveform at 48,000 Hz -> the
aligned clean clip.

Upstream splits are speaker-disjoint by construction: 28 train
speakers, 2 test speakers. Licensed CC BY 4.0.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("voicebank_demand")

SAMPLE_RATE = 48000


class VoicebankDemand:
	"""Lazy paired noisy/clean [1, T] WAV waveforms + [N]
	splits/speakers/lengths."""

	def __init__(
		self,
		splits: "oa.Matrix",
		speakers: "oa.Matrix",
		lengths: "oa.Matrix",
		clips: list,
		speaker_names: list,
		clean_dir: Path,
		noisy_dir: Path,
		engine: "oa.Runtime",
	):
		self._splits = splits
		self._speakers = speakers
		self._lengths = lengths
		self._clips = clips
		self._speaker_names = speaker_names
		self._clean_dir = clean_dir
		self._noisy_dir = noisy_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "VoicebankDemand":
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
		with open(extracted / "speakers.txt") as handle:
			speaker_names = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["splits"], resolved),
			matrix(fields["speakers"], resolved),
			matrix(fields["lengths"], resolved),
			clips,
			speaker_names,
			extracted / "clean",
			extracted / "noisy",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def splits(self) -> "oa.Matrix":
		"""[N] f32 upstream split membership (0 = train, 1 = test)."""
		return self._splits

	@property
	def speakers(self) -> "oa.Matrix":
		"""[N] f32 speaker indices into `speaker_names`."""
		return self._speakers

	@property
	def speaker_names(self) -> list:
		"""Speaker ids (`p226`-style) ordered by speaker index."""
		return self._speaker_names

	@property
	def lengths(self) -> "oa.Matrix":
		"""[N] f32 clip sample counts at SAMPLE_RATE."""
		return self._lengths

	def clip_id(self, index: int) -> str:
		"""<train|test>/<stem> clip id for one row."""
		return self._clips[index]

	def _decode(self, directory: Path, index: int) -> "oa.Matrix":
		audio = oa.audio.decode_file(
			str(directory / f"{self._clips[index]}.wav"),
			self._engine,
		)
		return audio.as_matrix()

	def waveform(self, index: int) -> "oa.Matrix":
		"""Lazily decode the noisy half of pair `index`."""
		return self._decode(self._noisy_dir, index)

	def clean_waveform(self, index: int) -> "oa.Matrix":
		"""Lazily decode the clean half of pair `index`."""
		return self._decode(self._clean_dir, index)

	def get_item(self, index: int) -> "oa.Matrix":
		"""Lazily decode the noisy half of pair `index`."""
		return self.waveform(index)

	def get_sample(self, index: int):
		"""(noisy waveform, clean waveform) pair for one clip."""
		return self.waveform(index), self.clean_waveform(index)
