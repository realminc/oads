"""Download and read OpenML tables with OADS's pinned manifests."""

import json
from pathlib import Path

from . import _native
from ._progress import resolve

__all__ = ["catalog", "load", "manifest"]


def catalog():
	"""Return the pack metadata keyed by OADS pack name."""
	return _native.openml_catalog()


def manifest(name):
	"""Return the verified-download manifest for an OpenML pack."""
	if not name.startswith("openml_"):
		raise ValueError(f"unknown OpenML pack {name!r}")
	return _native.pack_manifest(name)


def load(name, cache_dir=None, progress=True):
	"""Return relation, columns, and rows of a registered OpenML dataset."""
	manifest(name)
	fields = _native.load(
		name,
		cache_dir=str(Path(cache_dir)) if cache_dir is not None else None,
		progress=resolve(progress),
	)
	return json.loads(fields["text"])
