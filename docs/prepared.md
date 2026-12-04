# Local prepared TFDS packs

OADS can stream a registered TensorFlow Datasets export from disk. These
registrations require caller-supplied data and are counted separately
from downloadable OADS packs. They preserve the original serialized
TF Example values.

The [dataset catalog](datasets.md) lists the
pinned versions and split sizes. Use a TFDS version that supplies the listed
builder release and prepare it in TFRecord format, or point OADS at an
existing TFRecord export. Dataset-specific upstream access requirements
apply when preparing the files. See the [TFDS CLI](https://www.tensorflow.org/datasets/cli).

For example, prepare or supply the `tf_flowers` 3.0.1 export:

```bash
tfds build tf_flowers:3.0.1 --file_format=tfrecord --data_dir="$PWD/tfds-data"
```

Use the root above the dataset directories. OADS reads
`<root>/<dataset>/<version>/dataset_info.json` and standard TFDS shards such
as `tf_flowers-train.tfrecord-00000-of-00002`. The reader also exposes
`features.json` when present, or the inline schema from older exports.
The local path is read-only.

```python
from oads.prepared import PreparedDataset, catalog

print(catalog()["tf_flowers"])
flowers = PreparedDataset.open("tfds-data", "tf_flowers")
first = next(flowers.records("train"))
jpeg = first["image"][0]
label = first["label"][0]
```

```rust
use std::path::Path;

use oads::prepared::PreparedDataset;

fn main() -> oa::Result<()> {
	let flowers = PreparedDataset::open(Path::new("tfds-data"), "tf_flowers")?;
	if let Some(record) = flowers.records("train")?.next() {
		let record = record?;
		assert!(record.contains_key("label"));
	}
	Ok(())
}
```

Records are maps from flattened TFDS field paths to bytes, F32 values, or
signed 64-bit integers. Connector-specific decoding, such as converting JPEG
bytes to a device image, happens in the caller. Iteration follows physical
shard order. A full walk checks every frame and validates the number of
records in each shard. The reader needs neither TensorFlow nor a GPU.
