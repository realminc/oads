"""MedMNIST PneumoniaMNIST chest X-rays; see `oads.dataset.MatrixDataset`."""

from .. import _native
from ..dataset import MatrixDataset


class PneumoniaMnist(MatrixDataset):
	PACK = _native.pack_manifest("pneumonia_mnist")
	NAMES = ("Normal", "Pneumonia")

	@property
	def images(self):
		"""Full image matrix on the owning engine; alias of `x`."""
		return self.x
