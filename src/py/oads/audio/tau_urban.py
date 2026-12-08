"""TAU Urban Acoustic Scenes 2020 Mobile development corpus.

The TAU audio and meta members are materialized through `oads.pack`
under tau_urban/1.0.0 and their clips extract once to
`extracted/wav/<file>.wav` for reuse, with an `index.csv` joining
each clip to its scene class, recording device, and sample count
joined against upstream `meta.csv`. The supervised pair is a lazily
decoded [1, T] f32 mono waveform at 44,100 Hz -> the scene index.

Device ids: `a` = real device, `b`/`c`/`s1`-`s6` = simulated
devices. Licensed for non-commercial research use only by Tampere
University.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("tau_urban")

SAMPLE_RATE = 44100


class TauUrban:
	"""Lazy [1, T] mono waveforms + [N] scenes/devices/lengths."""

	def __init__(
		self,
		scenes: "oa.Matrix",
		devices: "oa.Matrix",
		lengths: "oa.Matrix",
		clips: list,
		scene_names: list,
		device_names: list,
		wav_dir: Path,
		engine: "oa.Runtime",
	):
		self._scenes = scenes
		self._devices = devices
		self._lengths = lengths
		self._clips = clips
		self._scene_names = scene_names
		self._device_names = device_names
		self._wav_dir = wav_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "TauUrban":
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
		with open(extracted / "scenes.txt") as handle:
			scene_names = [line.strip() for line in handle]
		with open(extracted / "devices.txt") as handle:
			device_names = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["scenes"], resolved),
			matrix(fields["devices"], resolved),
			matrix(fields["lengths"], resolved),
			clips,
			scene_names,
			device_names,
			extracted / "wav",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def scenes(self) -> "oa.Matrix":
		"""[N] f32 scene indices into `scene_names`."""
		return self._scenes

	@property
	def scene_names(self) -> list:
		"""Scene class names ordered by scene index."""
		return self._scene_names

	@property
	def devices(self) -> "oa.Matrix":
		"""[N] f32 device indices into `device_names`."""
		return self._devices

	@property
	def device_names(self) -> list:
		"""Device ids ordered by device index."""
		return self._device_names

	@property
	def lengths(self) -> "oa.Matrix":
		"""[N] f32 clip sample counts at SAMPLE_RATE."""
		return self._lengths

	def clip_id(self, index: int) -> str:
		"""Clip basename (no .wav) for one row."""
		return self._clips[index]

	def waveform(self, index: int) -> "oa.Matrix":
		"""Lazily decode clip `index` to a [2, T] f32 stereo waveform."""
		return self.get_item(index)

	def get_item(self, index: int) -> "oa.Matrix":
		"""Lazily decode clip `index` to a [2, T] f32 stereo waveform."""
		audio = oa.audio.decode_file(
			str(self._wav_dir / f"{self._clips[index]}.wav"),
			self._engine,
		)
		return audio.as_matrix()

	def get_sample(self, index: int):
		"""(waveform, scene index) pair for one clip."""
		return self.get_item(index), (
			self._scenes.slice(0, index, index + 1).reshape([1])
		)
