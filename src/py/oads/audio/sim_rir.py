"""OpenSLR SLR26 simulated room impulse responses.

sim_rir_8k.zip and sim_rir_16k.zip are materialized through
`oads.pack` under sim_rir/1.0.0 and their clips extract once to
`<pack>/extracted/wav/<rate>/<room>/` for reuse, with an `index.csv`
joining each clip to its room category, recording rate, and sample
count. The supervised pair is a lazily decoded [1, T] f32 mono WAV
waveform -> the room index.

The corpus carries no official split; `rooms`/`sample_rates` carry
the membership a consumer partitions on — for example holding a
whole room category out for unseen-room evaluation. Image-method
simulated RIRs complementary to the measured rooms in rirs_noises.
Licensed Apache-2.0.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("sim_rir")


class SimRir:
	"""Lazy [1, T] WAV waveforms + [N] rooms/sample_rates/lengths."""

	def __init__(
		self,
		rooms: "oa.Matrix",
		sample_rates: "oa.Matrix",
		lengths: "oa.Matrix",
		clips: list,
		room_names: list,
		wav_dir: Path,
		engine: "oa.Runtime",
	):
		self._rooms = rooms
		self._sample_rates = sample_rates
		self._lengths = lengths
		self._clips = clips
		self._room_names = room_names
		self._wav_dir = wav_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		cache_dir=None,
		progress=True,
	) -> "SimRir":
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
		with open(extracted / "rooms.txt") as handle:
			room_names = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["rooms"], resolved),
			matrix(fields["sample_rates"], resolved),
			matrix(fields["lengths"], resolved),
			clips,
			room_names,
			extracted / "wav",
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def rooms(self) -> "oa.Matrix":
		"""[N] f32 room-category indices into `room_names`."""
		return self._rooms

	@property
	def room_names(self) -> list:
		"""Room category names ordered by room index."""
		return self._room_names

	@property
	def sample_rates(self) -> "oa.Matrix":
		"""[N] f32 recording rates (8000 or 16000)."""
		return self._sample_rates

	@property
	def lengths(self) -> "oa.Matrix":
		"""[N] f32 clip sample counts."""
		return self._lengths

	def clip_id(self, index: int) -> str:
		"""<rate>/<room>/<file> clip id for one row."""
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
		"""(waveform, room index) pair for one clip."""
		return self.get_item(index), (
			self._rooms.slice(0, index, index + 1).reshape([1])
		)
