"""Verify the OADS raw MNIST samples against the TFDS IDX inputs."""

import gzip
import hashlib
import struct

import pytest

from oads.image import Mnist


@pytest.mark.parametrize(
	("split", "prefix", "count", "image_sha", "label_sha"),
	[
		("train", "train", 60000,
		 "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
		 "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"),
		("test", "t10k", 10000,
		 "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
		 "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
	],
)
def test_mnist_matches_tfds_idx_fields(engine, cache_root, split, prefix, count, image_sha, label_sha):
	dataset = Mnist.load(engine=engine, split=split, cache_dir=cache_root, normalize=False, progress=False)
	pack_dir = cache_root / "mnist" / Mnist.PACK["version"]
	images_path = pack_dir / f"{prefix}-images-idx3-ubyte.gz"
	labels_path = pack_dir / f"{prefix}-labels-idx1-ubyte.gz"

	for path, expected in [(images_path, image_sha), (labels_path, label_sha)]:
		with path.open("rb") as member:
			assert hashlib.file_digest(member, "sha256").hexdigest() == expected

	with gzip.open(images_path, "rb") as images, gzip.open(labels_path, "rb") as labels:
		assert struct.unpack(">4I", images.read(16)) == (2051, count, 28, 28)
		assert struct.unpack(">2I", labels.read(8)) == (2049, count)
		assert dataset.images.shape == [count, 1, 28, 28]
		assert dataset.labels.read_f32() == list(labels.read())
		for index in (0, count // 2, count - 1):
			images.seek(16 + index * 784)
			assert dataset.get_item(index).read_f32() == list(images.read(784))
