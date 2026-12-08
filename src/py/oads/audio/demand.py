"""DEMAND multichannel acoustic noise corpus.

Each <env>_<rate>.zip member is materialized through `oads.pack`
under demand/1.0.0 and its channel recordings extract once to
`<pack>/extracted/wav/<env>/<rate>/chNN.wav` for reuse, with an
`index.csv` joining each clip to its environment, channel number,
recording rate, and sample count. The supervised pair is a lazily
decoded [1, T] f32 mono WAV waveform -> the environment index.

The corpus carries no official split; `environments`/`channels`/
`sample_rates` carry the membership a consumer partitions on — for
example holding an entire environment out for unseen-noise
evaluation. SCAFE ships only a 48 kHz member upstream. Licensed
CC BY 4.0 per the Zenodo record.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("demand")


class Demand:
	"""Lazy [1, T] WAV waveforms + [N] env/channel/rate/lengths."""

	def __init__(
		self,
		environments: "oa.Matrix",
		channels: "oa.Matrix",
		sample_rates: "oa.Matrix",
		lengths: "oa.Matrix",
		clips: list,
		env_names: list,
		wav_dir: Path,
		engine: "oa.Runtime",
	):
		self._environments = environments
		self._channels = channels
		self._sample_rates = sample_rates
		self._lengths = lengths
		self._clips = clips
		self._env_names = env_names
		self._wav_dir = wav_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "Demand":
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
		with open(extracted / "envs.txt") as handle:
			env_names = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["environments"], resolved),
			matrix(fields["channels"], resolved),
			matrix(fields["sample_rates"], resolved),
			matrix(fields["lengths"], resolved),
			clips,
			env_names,
			extracted / "wav",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def environments(self) -> "oa.Matrix":
		"""[N] f32 environment indices into `env_names`."""
		return self._environments

	@property
	def env_names(self) -> list:
		"""Environment names ordered by environment index."""
		return self._env_names

	@property
	def channels(self) -> "oa.Matrix":
		"""[N] f32 channel numbers (1..=16)."""
		return self._channels

	@property
	def sample_rates(self) -> "oa.Matrix":
		"""[N] f32 recording rates (16000 or 48000)."""
		return self._sample_rates

	@property
	def lengths(self) -> "oa.Matrix":
		"""[N] f32 clip sample counts."""
		return self._lengths

	def clip_id(self, index: int) -> str:
		"""<env>/<rate>/chNN clip id for one row."""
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
		"""(waveform, environment index) pair for one clip."""
		return self.get_item(index), (
			self._environments.slice(0, index, index + 1).reshape([1])
		)
