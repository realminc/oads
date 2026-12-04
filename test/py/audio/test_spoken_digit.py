"""Test the TFDS Spoken Digit fields through the Python loader."""

from oads.audio import SpokenDigit


def test_spoken_digit_preserves_pcm_labels_and_filenames(engine):
	dataset = SpokenDigit.load(engine=engine, progress=False)
	assert dataset.split == "train"
	assert dataset.SAMPLE_RATE == 8000
	assert dataset.waveforms.shape == [2500, 1, 18262]
	assert len(dataset.filenames) == 2500
	assert dataset.filenames[0] == "0_george_0.wav"
	assert dataset.filenames[-1] == "9_yweweler_9.wav"

	waveform, label = dataset.get_sample(0)
	samples = waveform.read_f32()
	expected = [-1489, -962, -606, 163, 1033, 1669, 2129, 2680]
	assert samples[:8] == [sample / 32768 for sample in expected]
	assert dataset.lengths.read_f32()[0] == 2384
	assert all(sample == 0 for sample in samples[2384:])
	assert label.read_f32() == [0.0]
