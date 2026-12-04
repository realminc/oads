"""SmartWatch Gestures variable-length sequence contract."""

import pytest

from oads.time_series import SmartwatchGestures


def test_smartwatch_gestures_elapsed_clocks_and_metadata(engine):
	dataset = SmartwatchGestures.load(engine=engine, progress=False)
	assert len(dataset) == 3251
	assert dataset.events.shape == [64070, 6]
	assert dataset.event_lengths.shape == [3251]
	assert dataset.gestures.shape == [3251]
	assert dataset.participants.shape == [3251]
	assert dataset.attempts.shape == [3251]
	assert dataset.classes[0] == "right"
	assert dataset.classes[19] == "left-up-squiggle"

	first_record = dataset.record(0)
	assert first_record == {
		"key": 10101,
		"path": "gestures-dataset/U01/01/01.txt",
		"participant": 1,
		"attempt": 1,
		"gesture": 0,
		"length": 14,
		"start_time_millis": 1384186054309,
		"start_time_nanos": 78952598976553,
		"start_time_event": 1452892000000,
	}
	last_record = dataset.record(3250)
	assert last_record["key"] == 82020
	assert last_record["path"] == "gestures-dataset/U08/20/20.txt"
	assert last_record["gesture"] == 19

	first = dataset.sequence(0)
	assert first.shape == [14, 6]
	rows = first.read_f32()
	assert rows[:6] == pytest.approx([0.0, 0.0, 0.0, 1.532289, -0.919373, 10.113108])
	assert rows[6:12] == pytest.approx([110.0, 109.802246, 110.0, 0.919373, -0.919373, 9.959879])

	x, y = dataset.get_sample(0)
	assert x.shape == [14, 6]
	assert y.read_f32() == [0.0]
	assert dataset.sequence(3250).shape == [20, 6]
	assert dataset.sequence(-1).shape == [20, 6]
	assert dataset.record(-1)["path"] == "gestures-dataset/U08/20/20.txt"
	with pytest.raises(IndexError):
		dataset.sequence(3251)
