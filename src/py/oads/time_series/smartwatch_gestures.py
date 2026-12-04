"""SmartWatch Gestures variable-length acceleration sequences."""

import json
from array import array
from itertools import accumulate
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix


class SmartwatchGestures:
	"""Flat [T, 6] event storage with variable-length [L, 6] samples.

	Event columns are elapsed `time_millis` milliseconds, elapsed
	`time_nanos` milliseconds, elapsed `time_event` milliseconds, then
	accelerometer x/y/z. Clocks are relative to the first row of their
	sequence because the absolute source clocks exceed exact f32 integer
	range. `record(index)` carries the exact absolute start timestamps.
	"""

	PACK = _native.pack_manifest("smartwatch_gestures")
	GESTURES = (
		"right",
		"left",
		"up",
		"down",
		"circle-clockwise",
		"circle-counter-clockwise",
		"square-clockwise",
		"square-counter-clockwise",
		"up-left",
		"up-right",
		"right-down",
		"left-down",
		"right-v",
		"left-v",
		"right-^",
		"left-^",
		"left-down-squiggle",
		"right-down-squiggle",
		"right-up-squiggle",
		"left-up-squiggle",
	)

	@classmethod
	def load(cls, engine=None, cache_dir=None, progress=True):
		"""Fetch, verify, decode, and upload all 3,251 sequences."""
		fields = _native.load(
			cls.PACK["name"],
			cache_dir=str(Path(cache_dir)) if cache_dir is not None else None,
			progress=resolve(progress),
		)
		runtime = engine if engine is not None else oa.Runtime.current()
		length_values = array("f", fields["event_lengths"]["data"])
		lengths = [int(value) for value in length_values]
		offsets = [0, *accumulate(lengths)]
		return cls(
			matrix(fields["events"], runtime),
			matrix(fields["event_lengths"], runtime),
			matrix(fields["gestures"], runtime),
			matrix(fields["participants"], runtime),
			matrix(fields["attempts"], runtime),
			offsets,
			json.loads(fields["text"]),
		)

	def __init__(self, events, event_lengths, gestures, participants, attempts, offsets, records):
		self._events = events
		self._event_lengths = event_lengths
		self._gestures = gestures
		self._participants = participants
		self._attempts = attempts
		self._offsets = offsets
		self._records = records

	def __len__(self):
		return len(self._records)

	@property
	def events(self):
		"""Flat [T, 6] f32 elapsed-clock/acceleration matrix."""
		return self._events

	@property
	def event_lengths(self):
		"""[N] f32 row count per sequence."""
		return self._event_lengths

	@property
	def gestures(self):
		"""[N] f32 zero-based gesture indices into `GESTURES`."""
		return self._gestures

	@property
	def participants(self):
		"""[N] f32 one-based participant numbers."""
		return self._participants

	@property
	def attempts(self):
		"""[N] f32 one-based attempt numbers."""
		return self._attempts

	@property
	def classes(self):
		"""Gesture names in class-index order."""
		return self.GESTURES

	def record(self, index):
		"""Return a copy of the exact host metadata for one sequence."""
		return self._records[index].copy()

	def sequence(self, index):
		"""Return one variable-length [L, 6] f32 sequence slice."""
		index = self._index(index)
		return self._events.slice(0, self._offsets[index], self._offsets[index + 1])

	def get_item(self, index):
		"""Event matrix for one sequence index."""
		return self.sequence(index)

	def get_sample(self, index):
		"""(events, gesture label) pair for one sequence."""
		index = self._index(index)
		return self.sequence(index), self._gestures.slice(0, index, index + 1)

	def _index(self, index):
		if index < 0:
			index += len(self)
		if index < 0 or index >= len(self):
			raise IndexError("smartwatch_gestures index is outside the dataset")
		return index
