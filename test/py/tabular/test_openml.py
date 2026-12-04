"""The OpenML catalog shares the ordinary verified pack transport."""

from oads import openml


def test_openml_catalog_exposes_real_manifests():
	entries = openml.catalog()
	assert len(entries) >= 96
	assert len({entry["openml_id"] for entry in entries.values()}) == len(entries)
	for name, entry in entries.items():
		assert name.startswith("openml_")
		assert entry["rows"] > 0 and entry["columns"] > 0
		assert openml.manifest(name)["files"][0]["name"] == "data.arff"
