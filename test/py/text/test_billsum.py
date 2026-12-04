"""Independent TFDS BillSum archive fixtures for both US splits and California."""

import hashlib

import pytest

from oads.text import BillSum


@pytest.mark.parametrize(
	("split", "digests"),
	[
		("train", (
			"586869bd2e092aa5d6d19a3ce1921a9c9eff73910fb01c86b7d3fb692e269130",
			"482af6aaec1ce586c40919ae09670e3ab9a441e8d8af940b956251e8ec5d7364",
			"9168a4b4d0ae7d6d3c524204c27e0d30d90fe42456d93f23e0cc0c33db95f6b1",
		)),
		("test", (
			"996471f2185f099767fb047ebc07de1ad40ce17743553bd0c007f250a964267f",
			"3b9aa5808f3dbaa00430dd0a65a74d9e7b7a53ac775c0a9650cd26cd81d4c5d2",
			"59d64162383c83df541b2855dd383565b5bea985a41959a90d528b3a8617bff4",
		)),
		("ca_test", (
			"f9928882c699bb7ff7452a72418d1ea989cf3786693716f3e5f37dda5bdd6ae8",
			"ab130146d6545612b5108203ba6b77478df467c61e5ca8011d8d4d1b47db1d54",
			"fa39657ff2829f0e509341b50476365472dc20351cc6bd323170abd05713b3af",
		)),
	],
)
def test_billsum_preserves_tfds_fields(engine, split, digests):
	dataset = BillSum.load(engine=engine, split=split, count=2, progress=False)
	assert dataset.split == split
	assert len(dataset) == 2
	first = dataset.record(0)
	assert set(first) == {"text", "summary", "title"}
	assert tuple(hashlib.sha256(first[field].encode()).hexdigest() for field in ("text", "summary", "title")) == digests
	text, summary = dataset.get_sample(0)
	assert bytes(text.read_u8()) == first["text"].encode()
	assert bytes(summary.read_u8()) == first["summary"].encode()
	assert len(BillSum.load(engine=engine, split=split, count=0, progress=False)) == 0
