//! Dense ARFF reader for the pinned OpenML tabular packs.

use std::borrow::Cow;
use std::collections::HashSet;
use std::io::BufRead;

use oa::{Error, Result};

use super::{Cell, Column, Kind, Table};

pub(super) fn read(source: impl BufRead, rows: usize, columns: usize) -> Result<Table> {
	let mut table = Table {
		relation: String::new(),
		columns: Vec::with_capacity(columns),
		rows: Vec::with_capacity(rows),
	};
	let mut in_data = false;
	for (index, line) in source.lines().enumerate() {
		let line = line.map_err(|error| Error::io("read OpenML ARFF", error))?;
		let line = line.trim_start_matches('\u{feff}').trim();
		if line.is_empty() || line.starts_with('%') {
			continue;
		}
		let result = if in_data {
			read_row(&mut table, line, rows)
		} else {
			read_header(&mut table, line, &mut in_data)
		};
		result.map_err(|error| Error::data_loss(format!("OpenML ARFF line {}: {error}", index + 1)))?;
	}
	if !in_data
		|| table.relation.is_empty()
		|| table.columns.len() != columns
		|| table.rows.len() != rows
	{
		return Err(Error::data_loss(format!(
			"OpenML ARFF has {} rows and {} columns; expected {rows} rows and {columns} columns",
			table.rows.len(),
			table.columns.len()
		)));
	}
	let names = table
		.columns
		.iter()
		.map(|column| &column.name)
		.collect::<HashSet<_>>();
	if names.len() != columns {
		return Err(Error::data_loss(
			"OpenML ARFF contains duplicate column names",
		));
	}
	Ok(table)
}

fn read_header(table: &mut Table, line: &str, in_data: &mut bool) -> Result<()> {
	let end = line.find(char::is_whitespace).unwrap_or(line.len());
	let (directive, rest) = line.split_at(end);
	let rest = rest.trim_start();
	match directive.to_ascii_lowercase().as_str() {
		"@relation" if table.relation.is_empty() => {
			table.relation = complete_value(rest)?.value.into_owned();
		}
		"@attribute" => {
			let (name, tail) = value(rest, |c| c.is_whitespace() || c == '%')?;
			let tail = tail.trim_start();
			let kind = if let Some(variants) = tail.strip_prefix('{') {
				let (values, rest) = values_until(variants, Some('}'))?;
				if !is_end(rest) {
					return Err(Error::data_loss("trailing input after nominal attribute"));
				}
				Kind::Nominal(values.into_iter().map(|v| v.value.into_owned()).collect())
			} else {
				let type_name = complete_value(tail)?.value;
				match type_name.to_ascii_lowercase().as_str() {
					"numeric" | "real" => Kind::Numeric,
					"integer" => Kind::Integer,
					"string" => Kind::Text,
					_ => {
						return Err(Error::data_loss(format!(
							"unsupported attribute type '{type_name}'"
						)));
					}
				}
			};
			table.columns.push(Column {
				name: name.value.into_owned(),
				kind,
			});
		}
		"@data" if is_end(rest) => *in_data = true,
		_ => {
			return Err(Error::data_loss(format!(
				"unexpected header directive '{directive}'"
			)));
		}
	}
	Ok(())
}

fn read_row(table: &mut Table, line: &str, expected_rows: usize) -> Result<()> {
	if table.rows.len() == expected_rows {
		return Err(Error::data_loss("too many data rows"));
	}
	let (values, _) = values_until(line, None)?;
	if values.len() != table.columns.len() {
		return Err(Error::data_loss(format!(
			"row has {} values; expected {}",
			values.len(),
			table.columns.len()
		)));
	}
	let cells = values
		.into_iter()
		.zip(&table.columns)
		.map(|(token, column)| {
			let text = token.value;
			if !token.quoted && text == "?" {
				return Ok(Cell::Missing);
			}
			match &column.kind {
				Kind::Text => Ok(Cell::Text(text.into_owned())),
				Kind::Nominal(categories) if categories.iter().any(|category| category == &text) => {
					Ok(Cell::Text(text.into_owned()))
				}
				Kind::Numeric => text
					.parse::<f64>()
					.ok()
					.filter(|value| value.is_finite())
					.map(Cell::Numeric)
					.ok_or_else(|| invalid_value(column)),
				Kind::Integer => text
					.parse::<i64>()
					.map(Cell::Integer)
					.map_err(|_| invalid_value(column)),
				Kind::Nominal(_) => Err(invalid_value(column)),
			}
		})
		.collect::<Result<Vec<_>>>()?;
	table.rows.push(cells);
	Ok(())
}

fn invalid_value(column: &Column) -> Error {
	Error::data_loss(format!("invalid value for column '{}'", column.name))
}

struct Token<'a> {
	value: Cow<'a, str>,
	quoted: bool,
}

fn is_end(rest: &str) -> bool {
	let rest = rest.trim_start();
	rest.is_empty() || rest.starts_with('%')
}

fn complete_value(input: &str) -> Result<Token<'_>> {
	let (token, remainder) = value(input, |c| c == '%')?;
	if !is_end(remainder) {
		return Err(Error::data_loss("trailing input after value"));
	}
	Ok(token)
}

fn values_until(mut input: &str, end: Option<char>) -> Result<(Vec<Token<'_>>, &str)> {
	let mut tokens = Vec::new();
	loop {
		let (token, rest) = value(input, |c| c == ',' || c == '%' || end == Some(c))?;
		tokens.push(token);
		let rest = rest.trim_start();
		if let Some(tail) = rest.strip_prefix(',') {
			input = tail;
		} else if let Some(end) = end {
			let tail = rest
				.strip_prefix(end)
				.ok_or_else(|| Error::data_loss("unclosed nominal declaration"))?;
			return Ok((tokens, tail));
		} else if is_end(rest) {
			return Ok((tokens, rest));
		} else {
			return Err(Error::data_loss("expected a comma or the end of the row"));
		}
	}
}

fn value(input: &str, is_stop: impl Fn(char) -> bool) -> Result<(Token<'_>, &str)> {
	let input = input.trim_start();
	if let Some(quote @ ('\'' | '"')) = input.chars().next() {
		let mut text = String::new();
		let mut chars = input[1..].char_indices();
		while let Some((offset, c)) = chars.next() {
			if c == quote {
				return Ok((
					Token {
						value: Cow::Owned(text),
						quoted: true,
					},
					&input[offset + 2..],
				));
			}
			let decoded = if c == '\\' {
				match chars.next().map(|(_, next)| next) {
					Some('n') => '\n',
					Some('r') => '\r',
					Some('t') => '\t',
					Some('\\') => '\\',
					Some('\'') => '\'',
					Some('"') => '"',
					_ => return Err(Error::data_loss("unsupported escape in quoted ARFF value")),
				}
			} else {
				c
			};
			text.push(decoded);
		}
		Err(Error::data_loss("unterminated quoted ARFF value"))
	} else {
		let end = input.find(is_stop).unwrap_or(input.len());
		let token = input[..end].trim_end();
		if token.is_empty() {
			return Err(Error::data_loss("missing ARFF token"));
		}
		Ok((
			Token {
				value: Cow::Borrowed(token),
				quoted: false,
			},
			&input[end..],
		))
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn retains_quoted_categories_numeric_precision_and_missing_values() -> Result<()> {
		let source = br#"
			% header comment
			@relation 'test % table'
			@attribute "big integer" integer
			@attribute category {'?', 'with, comma'}
			@attribute score numeric
			@attribute text string
			@data
			-9223372036854775808,'with, comma',1.0000000000000002,'row\nquoted'
			?,'?',?,"quoted % value" % outside comment
		"#;
		let table = read(&source[..], 2, 4)?;
		assert_eq!(table.relation, "test % table");
		assert_eq!(table.columns[0].name, "big integer");
		assert_eq!(
			table.columns[1].kind,
			Kind::Nominal(vec!["?".into(), "with, comma".into()])
		);
		assert_eq!(
			table.rows[0],
			[
				Cell::Integer(i64::MIN),
				Cell::Text("with, comma".into()),
				Cell::Numeric(1.0000000000000002),
				Cell::Text("row\nquoted".into()),
			]
		);
		assert_eq!(
			table.rows[1],
			[
				Cell::Missing,
				Cell::Text("?".into()),
				Cell::Missing,
				Cell::Text("quoted % value".into()),
			]
		);
		Ok(())
	}
}
