"""Oxford-IIIT pet breeds — official trainval/test split, species,
filenames, trimaps, and head boxes.

TFDS `train` reads the upstream `trainval.txt` list (3,680 images) and
`test` reads `test.txt` (3,669). Labels are the canonical 37-breed
indices; species is 0 for cats and 1 for dogs.
"""

from array import array
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("oxford_iiit_pet")

#: Breed names in label order (upstream class id order, shared by TFDS).
#: Capitalized names are cat breeds.
NAMES = [
	"Abyssinian", "american_bulldog", "american_pit_bull_terrier", "basset_hound",
	"beagle", "Bengal", "Birman", "Bombay", "boxer", "British_Shorthair",
	"chihuahua", "Egyptian_Mau", "english_cocker_spaniel", "english_setter",
	"german_shorthaired", "great_pyrenees", "havanese", "japanese_chin",
	"keeshond", "leonberger", "Maine_Coon", "miniature_pinscher", "newfoundland",
	"Persian", "pomeranian", "pug", "Ragdoll", "Russian_Blue", "saint_bernard",
	"samoyed", "scottish_terrier", "shiba_inu", "Siamese", "Sphynx",
	"staffordshire_bull_terrier", "wheaten_terrier", "yorkshire_terrier",
]

#: Species per breed label in TFDS order: 0 is Cat, 1 is Dog.
SPECIES = [
	0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1,
	0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1,
]


class OxfordIiitPet:
	"""Lazy [1, 3, H, W] f32 NCHW images + [N] class labels."""

	def __init__(self, labels, label_list, paths, classes, size, engine):
		self._labels = labels
		self._label_list = label_list
		self._paths = paths
		self._classes = classes
		self._size = size
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		split: str = "train",
		size=None,
		cache_dir=None,
		progress=True,
	) -> "OxfordIiitPet":
		"""Fetch, verify, extract, and index the pack.

		Members stay in the extracted cache and decode lazily per
		sample. `size=(width, height)` resizes each image on access;
		progress=True renders the download bar; a callable receives
		(file, fetched, total) samples instead.
		"""
		fields = _native.load(
			PACK["name"],
			split=split,
			cache_dir=str(Path(cache_dir)) if cache_dir else None,
			progress=resolve(progress),
		)
		resolved = engine if engine is not None else oa.Runtime.current()
		root = Path(cache_dir) if cache_dir else Path(_native.data_root())
		extracted = root / PACK["name"] / PACK["version"] / "extracted"
		paths = [extracted / line for line in fields["text"].splitlines()]
		classes = (extracted / f".classes_{split}").read_text().splitlines()
		label_list = [int(v) for v in array("f", fields["labels"]["data"])]
		return cls(
			matrix(fields["labels"], resolved),
			label_list,
			paths,
			classes,
			size,
			resolved,
		)

	def __len__(self) -> int:
		return len(self._paths)

	@property
	def labels(self) -> "oa.Matrix":
		"""[N] f32 class indices into `classes`."""
		return self._labels

	@property
	def classes(self) -> list:
		"""Class names in label-index order."""
		return self._classes

	def path(self, index: int) -> Path:
		"""Extracted image path for row `index`."""
		return self._paths[index]

	def label(self, index: int) -> int:
		"""Class index for row `index` (host-side, no readback)."""
		return self._label_list[index]

	def image(self, index: int) -> "oa.Image":
		"""Lazily decode image `index` to a [1, 3, H, W] f32 NCHW image."""
		image = oa.image.decode_file(
			str(self._paths[index]), "rgb", self._engine
		)
		if self._size is not None:
			width, height = self._size
			return oa.image.resize(image, width, height)
		return image

	def get_item(self, index: int) -> "oa.Matrix":
		"""Lazily decode image `index` as a [3, H, W] matrix."""
		item = self.image(index).as_matrix()
		return item.reshape(item.shape[1:])

	def get_sample(self, index: int):
		"""(image, class label) pair for one row."""
		return self.get_item(index), self._labels.slice(0, index, index + 1)

	def _stem(self, index: int) -> str:
		return self._paths[index].stem

	def _annotations(self, index: int) -> Path:
		return self._paths[index].parent.parent / "annotations"

	def file_name(self, index: int) -> str:
		"""`<stem>.jpg` filename for row `index`, matching TFDS `file_name`."""
		return self._stem(index) + ".jpg"

	def species_at(self, index: int) -> int:
		"""Species for row `index`: 0 is Cat, 1 is Dog.

		Breed determines species one-to-one; the value derives from the
		canonical breed table rather than the annotation columns.
		"""
		breed = self._stem(index).rsplit("_", 1)[0]
		return SPECIES[NAMES.index(breed)]

	def trimap(self, index: int) -> "oa.Image":
		"""Lazily decode the trimap for row `index` as a [1, 1, H, W] f32
		grayscale image at its native size. Pixels carry the upstream
		annotations in unit scaling; exact indices recover with
		`round(value * 255)` — 1 is foreground, 2 background, 3 not
		classified.
		"""
		path = self._annotations(index) / "trimaps" / (self._stem(index) + ".png")
		return oa.image.decode_file(str(path), "gray", self._engine)

	def head_bbox(self, index: int) -> tuple:
		"""Normalized (ymin, xmin, ymax, xmax) head box for row `index`,
		matching TFDS `head_bbox`. Rows without an annotation XML — every
		test row and nine train rows — return zeros.
		"""
		path = self._annotations(index) / "xmls" / (self._stem(index) + ".xml")
		if not path.is_file():
			return (0.0, 0.0, 0.0, 0.0)
		text = path.read_text()

		def number(name):
			open_tag = f"<{name}>"
			start = text.index(open_tag) + len(open_tag)
			end = text.index(f"</{name}>", start)
			return float(text[start:end].strip())

		width = number("width")
		height = number("height")
		return (
			number("ymin") / height,
			number("xmin") / width,
			number("ymax") / height,
			number("xmax") / width,
		)
