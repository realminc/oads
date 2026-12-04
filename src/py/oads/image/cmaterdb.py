"""CMATERdb handwritten Indic numerals; see `oads.dataset.MatrixDataset`."""

from .. import _native
from ..dataset import MatrixDataset


class Cmaterdb(MatrixDataset):
	PACK = _native.pack_manifest("cmaterdb")

	@property
	def images(self):
		"""Full image matrix on the owning engine; alias of `x`."""
		return self.x
