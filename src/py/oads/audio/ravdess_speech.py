"""RAVDESS emotional speech audio (Livingstone & Russo 2018, Zenodo).

`Audio_Speech_Actors_01-24.zip` materializes through `oads.pack` under
`ravdess_speech/1.0.0` and its 1,440 clips extract once to
`<pack>/extracted/wav/`, with an `index.csv` decoding the filename
coding (emotion, intensity, statement, repetition, actor). The
supervised pair is a lazily decoded [1, T] f32 mono WAV waveform at
48,000 Hz -> the emotion index into `EMOTIONS`. Licensed
CC BY-NC-SA 4.0.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("ravdess_speech")

SAMPLE_RATE = 48000
EMOTIONS = [
	"neutral", "calm", "happy", "sad",
	"angry", "fearful", "disgust", "surprised",
]
STATEMENTS = [
	"Kids are talking by the door",
	"Dogs are sitting by the door",
]


class RavdessSpeech:
	"""Lazy [1, T] WAV waveforms + [N] labels/actors/lengths,
	1,440 clips over 8 emotions."""

	def __init__(
		self,
		labels, intensities, statements, repetitions,
		actors, lengths, clips, wav_dir, engine,
	):
		self._labels = labels
		self._intensities = intensities
		self._statements = statements
		self._repetitions = repetitions
		self._actors = actors
		self._lengths = lengths
		self._clips = clips
		self._wav_dir = wav_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "RavdessSpeech":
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
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["labels"], resolved),
			matrix(fields["intensities"], resolved),
			matrix(fields["statements"], resolved),
			matrix(fields["repetitions"], resolved),
			matrix(fields["actors"], resolved),
			matrix(fields["lengths"], resolved),
			clips,
			extracted / "wav",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def emotions(self) -> list:
		"""The 8 emotion names; label `i` names `emotions[i]`."""
		return EMOTIONS

	@property
	def labels(self) -> "oa.Matrix":
		"""[N] f32 emotion indices 0..=7 into `emotions`."""
		return self._labels

	@property
	def intensities(self) -> "oa.Matrix":
		"""[N] f32 intensities (1 = normal, 2 = strong)."""
		return self._intensities

	@property
	def statements(self) -> "oa.Matrix":
		"""[N] f32 statement ids 1..=2 into `STATEMENTS`."""
		return self._statements

	@property
	def repetitions(self) -> "oa.Matrix":
		"""[N] f32 repetition ids 1..=2."""
		return self._repetitions

	@property
	def actors(self) -> "oa.Matrix":
		"""[N] f32 actor ids 1..=24 (odd = male, even = female)."""
		return self._actors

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
		"""(waveform, emotion index) pair for one clip."""
		return self.get_item(index), (
			self._labels.slice(0, index, index + 1).reshape([1])
		)
