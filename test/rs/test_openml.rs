use std::collections::HashSet;
use std::path::PathBuf;

use oads::{decode, openml};

#[test]
fn openml_packs_are_individually_registered() -> oa::Result<()> {
	let catalog = openml::catalog();
	assert!(catalog.len() >= 96);
	let mut ids = HashSet::new();
	let mut digests = HashSet::new();
	for entry in catalog {
		let manifest = decode::manifest(entry.manifest.name)?;
		assert_eq!(manifest.name, entry.manifest.name);
		assert!(ids.insert(entry.openml_id));
		assert_eq!(manifest.files.len(), 1);
		assert!(digests.insert(manifest.files[0].shake256));
		assert!(entry.rows > 0 && entry.columns > 0);
	}
	Ok(())
}

#[test]
#[ignore = "requires network or cached OpenML payloads"]
fn reads_every_openml_payload() {
	let root =
		PathBuf::from(std::env::var_os("OADS_OPENML_TEST_ROOT").expect("OpenML test cache root"));
	let catalog = openml::catalog();
	std::thread::scope(|scope| {
		let workers = catalog
			.chunks(catalog.len().div_ceil(8))
			.map(|chunk| {
				let root = &root;
				scope.spawn(move || {
					let mut failures = Vec::new();
					for entry in chunk {
						let name = entry.manifest.name;
						match openml::load(name, Some(root)) {
							Ok(table) => {
								assert_eq!(table.rows.len(), entry.rows);
								assert_eq!(table.columns.len(), entry.columns);
								assert!(table.rows.iter().all(|row| row.len() == entry.columns));
							}
							Err(error) => failures.push(format!("{} ({name}): {error}", entry.openml_id)),
						}
					}
					failures
				})
			})
			.collect::<Vec<_>>();
		let failures = workers
			.into_iter()
			.flat_map(|worker| worker.join().expect("OpenML worker"))
			.collect::<Vec<_>>();
		assert!(failures.is_empty(), "{}", failures.join("\n"));
	});
}
