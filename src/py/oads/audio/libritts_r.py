"""LibriTTS-R Miipher-restored multi-speaker read-speech corpus.

train_clean_100.tar.gz, dev_clean.tar.gz, and test_clean.tar.gz are
materialized through `oads.pack` under libritts_r/1.0.0 and their
clips extract once to `<pack>/extracted/wav/<split>/<speaker>/<chapter>/`
for reuse, with an `index.csv` joining each utterance to its split,
speaker, and sample count. The supervised pair is a lazily decoded
[1, T] f32 WAV waveform at 24,000 Hz -> the speaker index into
`speakers`; normalized transcripts ride along as a [N, K] padded byte
matrix with [N] byte lengths. `split` selects one of the three members:
'train' -> train_clean_100, 'validation' -> dev_clean,
'test' -> test_clean.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("libritts_r")

SAMPLE_RATE = 24000


class LibrittsR:
	"""Lazy [1, T] WAV waveforms + [N] speaker ids/lengths."""

	def __init__(
		self,
		speaker_ids: "oa.Matrix",
		lengths: "oa.Matrix",
		transcripts: "oa.Matrix",
		transcript_lengths: "oa.Matrix",
		clips: list,
		speakers: list,
		wav_dir: Path,
		engine: "oa.Runtime",
	):
		self._speaker_ids = speaker_ids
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
	) -> "LibrittsR":
		"""Fetch, verify, extract, and index the selected split.

		split is 'train' (train_clean_100), 'validation' (dev_clean),
		or 'test' (test_clean). progress=True renders the download
		bar; a callable receives (file, fetched, total) samples instead.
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
				(row[0], row[1], row[2])
				for row in csv.reader(handle)
				if row[1] == _SPLIT_DIRS[split]
			]
		with open(extracted / "speakers.txt") as handle:
			speakers = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["speaker_ids"], resolved),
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
		"""(utterance id, split dir, speaker id) for one row."""
		return self._clips[index]

	def waveform(self, index: int) -> "oa.Matrix":
		"""Lazily decode clip `index` to a [1, T] f32 mono waveform."""
		return self.get_item(index)

	def get_item(self, index: int) -> "oa.Matrix":
		"""Lazily decode clip `index` to a [1, T] f32 mono waveform."""
		file, split, speaker = self._clips[index]
		chapter = file.split("_")[1]
		audio = oa.audio.decode_file(
			str(self._wav_dir / split / speaker / chapter / f"{file}.wav"),
			self._engine,
		)
		return audio.as_matrix()

	def get_sample(self, index: int):
		"""(waveform, speaker index) pair for one clip."""
		return self.get_item(index), (
			self._speaker_ids.slice(0, index, index + 1).reshape([1])
		)


_SPLIT_DIRS = {
	"train": "train-clean-100",
	"validation": "dev-clean",
	"test": "test-clean",
}
