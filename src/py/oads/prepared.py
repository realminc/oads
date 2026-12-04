"""Stream registered local TFDS exports without importing TensorFlow."""

from ._native import PreparedDataset, prepared_catalog as catalog

__all__ = ["PreparedDataset", "catalog"]
