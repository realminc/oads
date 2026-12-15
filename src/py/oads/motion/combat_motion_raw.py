"""CombatMotionRaw (CMR) variable-length combat motion clips."""

import json
from array import array
from itertools import accumulate
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix


class CombatMotionRaw:
	"""Flat [T, 263] feature + [T, 66] joint storage, [L, *] clip slices.

	The 14,883-clip raw superset of `CombatMotion` with one
	keyword-concatenated caption per clip — weaker text than CMP's
	curated triples. Feature rows are raw upstream values at 20 Hz on
	the 22-joint rig; `mean`/`std` carry the [263] statistics for the
	workload's normalization policy. Captions and per-clip metadata stay
	host-side in `record(index)`.
	"""

	PACK = _native.pack_manifest("combat_motion_raw")
	CLIP_COUNT = 14883
	FEATURE_DIM = 263
	JOINT_COUNT = 22
	SAMPLE_RATE_HZ = 20
	SPLIT_NAMES = ("train", "val", "test", "train_val")

	@classmethod
	def load(cls, engine=None, split: str = "train", count=None, cache_dir=None, progress=True):
		"""Fetch, verify, decode, and upload the selected split.

		`split` accepts "train", "validation" (val), or "test"; "trainval"
		is not reachable through the shared dispatch. `count` bounds the
		number of admitted clips from the front of the split order.
		`progress=True` renders the download bar.
		"""
		fields = _native.load(
			cls.PACK["name"],
			split=split,
			count=count,
			cache_dir=str(Path(cache_dir)) if cache_dir is not None else None,
			progress=resolve(progress),
		)
		runtime = engine if engine is not None else oa.Runtime.current()
		length_values = array("f", fields["clip_lengths"]["data"])
		lengths = [int(value) for value in length_values]
		offsets = [0, *accumulate(lengths)]
		return cls(
			matrix(fields["motions"], runtime),
			matrix(fields["joints"], runtime),
			matrix(fields["clip_lengths"], runtime),
			matrix(fields["split_masks"], runtime),
			matrix(fields["mean"], runtime),
			matrix(fields["std"], runtime),
			offsets,
			json.loads(fields["text"]),
		)

	def __init__(self, motions, joints, clip_lengths, split_masks, mean, std, offsets, records):
		self._motions = motions
		self._joints = joints
		self._clip_lengths = clip_lengths
		self._split_masks = split_masks
		self._mean = mean
		self._std = std
		self._offsets = offsets
		self._records = records

	def __len__(self):
		return len(self._records)

	@property
	def motions(self):
		"""Flat [T, 263] f32 feature matrix, upstream unstandardized rows."""
		return self._motions

	@property
	def joints(self):
		"""Flat [T, 66] f32 world-space joint position matrix."""
		return self._joints

	@property
	def clip_lengths(self):
		"""[N] f32 frame count per clip."""
		return self._clip_lengths

	@property
	def split_masks(self):
		"""[N, 4] f32 0/1 membership in `SPLIT_NAMES` column order."""
		return self._split_masks

	@property
	def mean(self):
		"""[263] f32 `Mean.npy` feature row."""
		return self._mean

	@property
	def std(self):
		"""[263] f32 `Std.npy` feature row."""
		return self._std

	def record(self, index):
		"""Return a copy of the exact host metadata for one clip."""
		return self._records[index].copy()

	def motion(self, index):
		"""Return one variable-length [L, 263] f32 feature slice."""
		index = self._index(index)
		return self._motions.slice(0, self._offsets[index], self._offsets[index + 1])

	def joint_positions(self, index):
		"""Return one variable-length [L, 66] f32 joint position slice."""
		index = self._index(index)
		return self._joints.slice(0, self._offsets[index], self._offsets[index + 1])

	def captions(self, index):
		"""Host-side caption records for clip `index`."""
		return self._records[self._index(index)]["captions"]

	def get_item(self, index):
		"""Feature matrix for one clip index."""
		return self.motion(index)

	def get_sample(self, index):
		"""(features, joint positions) pair for one clip."""
		index = self._index(index)
		return self.motion(index), self.joint_positions(index)

	def _index(self, index):
		if index < 0:
			index += len(self)
		if index < 0 or index >= len(self):
			raise IndexError("combat_motion_raw index is outside the dataset")
		return index
