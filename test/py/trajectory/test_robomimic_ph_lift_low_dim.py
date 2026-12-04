"""Robomimic Lift PH low-dim trajectory contract."""

import pytest

from oads.trajectory import RobomimicPhLiftLowDim


def test_robomimic_ph_lift_low_dim_trajectories_and_metadata(engine):
	dataset = RobomimicPhLiftLowDim.load(engine=engine, progress=False)
	assert len(dataset) == 200
	assert dataset.observations.shape == [9866, 55]
	assert dataset.actions.shape == [9866, 7]
	assert dataset.rewards.shape == [9866]
	assert dataset.discounts.shape == [9866]
	assert dataset.flags.shape == [9866, 3]
	assert dataset.states.shape == [9866, 32]
	assert dataset.step_lengths.shape == [200]
	assert dataset.horizons.shape == [200]
	assert dataset.episodes.shape == [200]
	assert dataset.masks.shape == [200, 8]
	assert dataset.observation_fields[0] == "object"
	assert dataset.observation_fields[-1] == "robot0_joint_vel"
	assert dataset.mask_names == (
		"train",
		"valid",
		"20_percent",
		"20_percent_train",
		"20_percent_valid",
		"50_percent",
		"50_percent_train",
		"50_percent_valid",
	)

	first_record = dataset.record(0)
	assert first_record == {
		"episode_id": "demo_0",
		"demo": 0,
		"steps": 60,
		"source_steps": 59,
		"horizon": 400,
		"masks": [False, True, False, False, False, False, False, False],
	}
	assert dataset.record(2)["episode_id"] == "demo_10"
	assert dataset.record(199)["episode_id"] == "demo_99"
	assert min(dataset.step_lengths.read_f32()) == 37.0
	assert max(dataset.step_lengths.read_f32()) == 65.0

	first = dataset.observation(0)
	assert first.shape == [60, 55]
	assert first.read_f32()[:15] == pytest.approx(
		[
			0.026449414,
			0.026981257,
			0.83142406,
			0.0,
			0.0,
			0.9691094,
			0.24663119,
			-0.11694359,
			-0.042210724,
			0.1804239,
			-0.09049418,
			-0.015229465,
			1.011848,
			0.9972276,
			-0.007232815,
		]
	)
	assert dataset.action(0).read_f32()[:7] == pytest.approx(
		[-0.0, 0.0, 0.0, 0.003814974, 0.14820713, 0.014479021, -1.0]
	)
	assert dataset.flag(0).read_f32()[:6] == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	assert dataset.flag(0).read_f32()[-3:] == [0.0, 1.0, 0.0]
	assert dataset.reward(0).read_f32()[-5:] == [1.0, 1.0, 1.0, 1.0, 0.0]
	assert dataset.discount(0).read_f32()[-5:] == [1.0, 1.0, 1.0, 1.0, 0.0]

	assert dataset.observation_field(0, "object").shape == [60, 10]
	assert dataset.observation_field(0, 1).read_f32()[:3] == pytest.approx(
		[-0.09049418, -0.015229465, 1.011848]
	)
	x, y = dataset.get_sample(0)
	assert x.shape == [60, 55]
	assert y.shape == [60, 7]
	assert dataset.observation(-1).shape == [47, 55]
	assert dataset.record(-1)["episode_id"] == "demo_99"
	with pytest.raises(IndexError):
		dataset.observation(200)
