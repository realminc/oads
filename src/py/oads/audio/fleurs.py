"""FLEURS en_us read-aloud speech (FLoRes-200 recordings).

en_us.tar.gz is materialized through `oads.pack` under fleurs/1.0.0
and its clips extract once to `<pack>/extracted/wav/<split>/` for
reuse, with an `index.csv` joining each utterance to its split,
speaker, sample count, gender, and normalized transcript. The
supervised pair is a lazily decoded [1, T] f32 WAV waveform at
16,000 Hz -> the speaker index into `speakers`; `genders` carries the
upstream 0/1 gender code, `transcripts` the normalized text as a
[N, K] padded byte matrix. `split` is 'train', 'validation' (dev), or
'test'.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("fleurs")

SAMPLE_RATE = 16000

_SPLIT_DIRS = {
	"train": "train",
	"validation": "dev",
	"test": "test",
}


class Fleurs:
	"""Lazy [1, T] WAV waveforms + [N] speaker ids/genders/lengths."""

	def __init__(
		self,
		speaker_ids: "oa.Matrix",
		genders: "oa.Matrix",
		lengths: "oa.Matrix",
		transcripts: "oa.Matrix",
		transcript_lengths: "oa.Matrix",
		clips: list,
		speakers: list,
		wav_dir: Path,
		engine: "oa.Runtime",
	):
		self._speaker_ids = speaker_ids
		self._genders = genders
		self._lengths = lengths
		self._transcripts = transcripts
		self._transcript_lengths = transcript_lengths
		self._clips = clips
		self._speakers = speakers
		self._wav_dir = wav_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		split: str = "train",
		cache_dir=None,
		progress=True,
	) -> "Fleurs":
		"""Fetch, verify, extract, and index the selected split.

		split is 'train', 'validation' (dev), or 'test'.
		progress=True renders the download bar; a callable receives
		(file, fetched, total) samples instead.
		"""
		fields = _native.load(
			PACK["name"],
			split=split,
			cache_dir=str(Path(cache_dir)) if cache_dir else None,
			progress=resolve(progress),
		)
		root = Path(cache_dir) if cache_dir else Path(_native.data_root())
		extracted = root / PACK["name"] / PACK["version"] / "extracted"
		with open(extracted / "index.csv", newline="") as handle:
			clips = [
				(row[0], row[1])
				for row in csv.reader(handle)
				if row[1] == _SPLIT_DIRS[split]
			]
		with open(extracted / "speakers.txt") as handle:
			speakers = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["speaker_ids"], resolved),
			matrix(fields["genders"], resolved),
			matrix(fields["lengths"], resolved),
			matrix(fields["transcripts"], resolved),
			matrix(fields["transcript_lengths"], resolved),
			clips,
			speakers,
			extracted / "wav",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def speakers(self) -> list:
		"""Sorted speaker ids; label index `i` names `speakers[i]`."""
		return self._speakers

	@property
	def speaker_ids(self) -> "oa.Matrix":
		"""[N] f32 speaker index matrix into `speakers`."""
		return self._speaker_ids

	@property
	def genders(self) -> "oa.Matrix":
		"""[N] f32 upstream gender codes (0 male, 1 female)."""
		return self._genders

	@property
	def lengths(self) -> "oa.Matrix":
		"""[N] f32 clip sample counts at SAMPLE_RATE."""
		return self._lengths

	@property
	def transcripts(self) -> "oa.Matrix":
		"""[N, K] f32 normalized transcript bytes, zero-padded."""
		return self._transcripts

	@property
	def transcript_lengths(self) -> "oa.Matrix":
		"""[N] f32 transcript byte lengths."""
		return self._transcript_lengths

	def clip_id(self, index: int) -> tuple:
		"""(file stem, split) for one row."""
		return self._clips[index]

	def waveform(self, index: int) -> "oa.Matrix":
		"""Lazily decode clip `index` to a [1, T] f32 mono waveform."""
		return self.get_item(index)

	def get_item(self, index: int) -> "oa.Matrix":
		"""Lazily decode clip `index` to a [1, T] f32 mono waveform."""
		file, split = self._clips[index]
		audio = oa.audio.decode_file(
			str(self._wav_dir / split / f"{file}.wav"),
			self._engine,
		)
		return audio.as_matrix()

	def get_sample(self, index: int):
		"""(waveform, speaker index) pair for one clip."""
		return self.get_item(index), (
			self._speaker_ids.slice(0, index, index + 1).reshape([1])
		)
