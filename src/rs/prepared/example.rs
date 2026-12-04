//! Private protobuf wire types for TensorFlow's Example / Feature messages.

use std::collections::BTreeMap;

use oa::{Error, Result};
use prost::Message;

use super::{Feature, Record};

#[derive(Message, PartialEq)]
struct Example {
	#[prost(message, optional, tag = "1")]
	features: Option<Features>,
}

#[derive(Message, PartialEq)]
struct Features {
	#[prost(btree_map = "string, message", tag = "1")]
	values: BTreeMap<String, Field>,
}

#[derive(Message, PartialEq)]
struct Field {
	#[prost(oneof = "field::Kind", tags = "1, 2, 3")]
	kind: Option<field::Kind>,
}

mod field {
	#[derive(prost::Oneof, PartialEq)]
	pub(super) enum Kind {
		#[prost(message, tag = "1")]
		Bytes(super::ByteValues),
		#[prost(message, tag = "2")]
		Float(super::FloatValues),
		#[prost(message, tag = "3")]
		Int64(super::IntValues),
	}
}

#[derive(Message, PartialEq)]
struct ByteValues {
	#[prost(bytes = "vec", repeated, tag = "1")]
	values: Vec<Vec<u8>>,
}

#[derive(Message, PartialEq)]
struct FloatValues {
	#[prost(float, repeated, packed = "true", tag = "1")]
	values: Vec<f32>,
}

#[derive(Message, PartialEq)]
struct IntValues {
	#[prost(int64, repeated, packed = "true", tag = "1")]
	values: Vec<i64>,
}

pub(super) fn decode(payload: &[u8]) -> Result<Record> {
	let example = Example::decode(payload)
		.map_err(|error| Error::data_loss(format!("invalid TensorFlow Example: {error}")))?;
	let features = example
		.features
		.ok_or_else(|| Error::data_loss("TensorFlow Example lacks features"))?;
	Ok(
		features
			.values
			.into_iter()
			.map(|(key, field)| {
				let value = match field.kind {
					Some(field::Kind::Bytes(values)) => Feature::Bytes(values.values),
					Some(field::Kind::Float(values)) => Feature::Float(values.values),
					Some(field::Kind::Int64(values)) => Feature::Int64(values.values),
					None => Feature::Unset,
				};
				(key, value)
			})
			.collect(),
	)
}
