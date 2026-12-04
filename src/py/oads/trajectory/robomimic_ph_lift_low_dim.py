"""Robomimic Lift PH low-dim trajectory dataset."""

import json
from array import array
from itertools import accumulate
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix


class RobomimicPhLiftLowDim:
	"""Flat [T, *] step storage with variable-length episode slices.

	The 200 source HDF5 episodes decode to flattened [T, 55]
	observations, [T, 7] actions, [T] rewards/discounts, [T, 3] flags,
	and [T, 32] simulator states. `get_item` returns one [L, 55]
	observation slice; `get_sample` returns `(observations, actions)`.
	"""

	PACK = _native.pack_manifest("robomimic_ph_lift_low_dim")
	OBSERVATION_FIELDS = (
		"object",
		"robot0_eef_pos",
		"robot0_eef_quat",
		"robot0_eef_vel_ang",
		"robot0_eef_vel_lin",
		"robot0_gripper_qpos",
		"robot0_gripper_qvel",
		"robot0_joint_pos",
		"robot0_joint_pos_cos",
		"robot0_joint_pos_sin",
		"robot0_joint_vel",
	)
	OBSERVATION_WIDTHS = (10, 3, 4, 3, 3, 2, 2, 7, 7, 7, 7)
	MASK_NAMES = (
		"train",
		"valid",
		"20_percent",
		"20_percent_train",
		"20_percent_valid",
		"50_percent",
		"50_percent_train",
		"50_percent_valid",
	)
	CONFIG_HORIZON = 400

	@classmethod
	def load(cls, engine=None, cache_dir=None, progress=True):
		"""Fetch, verify, decode, and upload all 200 episodes."""
		fields = _native.load(
			cls.PACK["name"],
			cache_dir=str(Path(cache_dir)) if cache_dir is not None else None,
			progress=resolve(progress),
		)
		runtime = engine if engine is not None else oa.Runtime.current()
		length_values = array("f", fields["step_lengths"]["data"])
		lengths = [int(value) for value in length_values]
		offsets = [0, *accumulate(lengths)]
		return cls(
			matrix(fields["observations"], runtime),
			matrix(fields["actions"], runtime),
			matrix(fields["rewards"], runtime),
			matrix(fields["discounts"], runtime),
			matrix(fields["flags"], runtime),
			matrix(fields["states"], runtime),
			matrix(fields["step_lengths"], runtime),
			matrix(fields["horizons"], runtime),
			matrix(fields["episodes"], runtime),
			matrix(fields["masks"], runtime),
			offsets,
			json.loads(fields["text"]),
		)

	def __init__(
		self,
		observations,
		actions,
		rewards,
		discounts,
		flags,
		states,
		step_lengths,
		horizons,
		episodes,
		masks,
		offsets,
		records,
	):
		self._observations = observations
		self._actions = actions
		self._rewards = rewards
		self._discounts = discounts
		self._flags = flags
		self._states = states
		self._step_lengths = step_lengths
		self._horizons = horizons
		self._episodes = episodes
		self._masks = masks
		self._offsets = offsets
		self._records = records

	def __len__(self):
		return len(self._records)

	@property
	def observations(self):
		"""Flat [T, 55] f32 observation matrix."""
		return self._observations

	@property
	def actions(self):
		"""Flat [T, 7] f32 action matrix."""
		return self._actions

	@property
	def rewards(self):
		"""[T] f32 reward matrix."""
		return self._rewards

	@property
	def discounts(self):
		"""[T] f32 discount matrix."""
		return self._discounts

	@property
	def flags(self):
		"""[T, 3] f32 first/last/terminal flag matrix."""
		return self._flags

	@property
	def states(self):
		"""Flat [T, 32] f32 simulator state matrix."""
		return self._states

	@property
	def step_lengths(self):
		"""[N] f32 decoded step count per episode."""
		return self._step_lengths

	@property
	def horizons(self):
		"""[N] f32 configured maximum horizon per episode."""
		return self._horizons

	@property
	def episodes(self):
		"""[N] f32 numeric demo suffix per episode."""
		return self._episodes

	@property
	def masks(self):
		"""[N, 8] f32 mask matrix in MASK_NAMES order."""
		return self._masks

	@property
	def observation_fields(self):
		"""Observation names in flattened column order."""
		return self.OBSERVATION_FIELDS

	@property
	def mask_names(self):
		"""Mask names in matrix column order."""
		return self.MASK_NAMES

	def record(self, index):
		"""Return a copy of the exact host metadata for one episode."""
		return self._records[index].copy()

	def observation(self, index):
		"""Return one variable-length [L, 55] f32 observation slice."""
		return self._rows(self._observations, index)

	def observation_field(self, index, field):
		"""Return one named [L, width] observation-field slice."""
		if isinstance(field, str):
			field = self.OBSERVATION_FIELDS.index(field)
		if field < 0 or field >= len(self.OBSERVATION_FIELDS):
			raise IndexError("robomimic_ph_lift_low_dim observation field is outside the schema")
		start = sum(self.OBSERVATION_WIDTHS[:field])
		return self.observation(index).slice(1, start, start + self.OBSERVATION_WIDTHS[field])

	def action(self, index):
		"""Return one [L, 7] f32 action slice."""
		return self._rows(self._actions, index)

	def reward(self, index):
		"""Return one [L] f32 reward slice."""
		return self._rows(self._rewards, index)

	def discount(self, index):
		"""Return one [L] f32 discount slice."""
		return self._rows(self._discounts, index)

	def flag(self, index):
		"""Return one [L, 3] f32 flag slice."""
		return self._rows(self._flags, index)

	def state(self, index):
		"""Return one [L, 32] f32 simulator state slice."""
		return self._rows(self._states, index)

	def get_item(self, index):
		"""Observation matrix for one episode index."""
		return self.observation(index)

	def get_sample(self, index):
		"""(observations, actions) pair for one episode."""
		index = self._index(index)
		return self.observation(index), self.action(index)

	def _rows(self, values, index):
		index = self._index(index)
		return values.slice(0, self._offsets[index], self._offsets[index + 1])

	def _index(self, index):
		if index < 0:
			index += len(self)
		if index < 0 or index >= len(self):
			raise IndexError("robomimic_ph_lift_low_dim index is outside the dataset")
		return index
