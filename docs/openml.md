# Downloadable OpenML packs

OADS fetches and SHAKE256-verifies each registered OpenML ARFF file on
first load. The [catalog](datasets.md) records the source ID, original
dimensions, and license label declared by OpenML. The cache follows the
same `OA_DATA_DIR` and per-load override as other packs.

```python
from oads import openml

metadata = openml.catalog()["openml_diamonds"]
table = openml.load("openml_diamonds")
assert len(table["rows"]) == metadata["rows"]
columns = [column["name"] for column in table["columns"]]
price = columns.index(metadata["target"])
print(table["rows"][0][price])
```

```rust
use oads::openml;

fn main() -> oa::Result<()> {
	let table = openml::load("openml_diamonds", None)?;
	assert_eq!(table.rows.len(), 53_940);
	Ok(())
}
```

The result is a host table in source order. Real values are F64, signed
integers are I64, and categorical and text values are strings. A bare
ARFF `?` remains missing. The column descriptions preserve declared
category order. Source target, row-ID, and ignored-column metadata is
available through the catalog. Choose your own device conversion,
preprocessing, and split policy.
