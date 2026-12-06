//! Canonical PCM WAV (RIFF/WAVE) parsing for clip packs.
//!
//! [`parse`] walks the RIFF chunk table and returns a borrowed [`WavView`]
//! describing the format chunk and the `data` payload. Loaders validate the
//! expected rate, channel count, and quantization against their pack's
//! contract; no resampling or format conversion happens here.

use oa::{Error, Result};

/// Borrowed view of one canonical WAV file's format fields and PCM payload.
pub(crate) struct WavView<'a> {
	/// WAVE format tag: 1 = integer PCM, 3 = IEEE float.
	pub(crate) format: u16,
	/// Samples per second per channel.
	pub(crate) sample_rate: u32,
	/// Interleaved channel count.
	pub(crate) channels: u16,
	/// Quantization bits per sample.
	pub(crate) bits_per_sample: u16,
	/// Little-endian PCM payload, interleaved by channel.
	pub(crate) pcm: &'a [u8],
}

/// Parse a RIFF/WAVE buffer into a [`WavView`].
///
/// # Errors
///
/// Returns `data_loss` when the buffer is not WAVE, a chunk is truncated,
/// the `fmt ` or `data` chunk is missing, or the encoding is not PCM.
pub(crate) fn parse(bytes: &[u8]) -> Result<WavView<'_>> {
	if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
		return Err(Error::data_loss("not a RIFF/WAVE file"));
	}
	let mut offset = 12;
	let mut fmt = None;
	let mut pcm = None;
	while offset + 8 <= bytes.len() {
		let id = &bytes[offset..offset + 4];
		let size = le32(&bytes[offset + 4..offset + 8]) as usize;
		let start = offset + 8;
		let end = start
			.checked_add(size)
			.ok_or_else(|| Error::data_loss("wav chunk size overflows usize"))?;
		if end > bytes.len() {
			return Err(Error::data_loss("wav chunk extends past the file"));
		}
		match id {
			b"fmt " => fmt = Some(&bytes[start..end]),
			b"data" => {
				pcm = Some(&bytes[start..end]);
				break;
			}
			_ => {}
		}
		offset = end + (size & 1);
	}
	let fmt = fmt.ok_or_else(|| Error::data_loss("wav file has no fmt chunk"))?;
	let pcm = pcm.ok_or_else(|| Error::data_loss("wav file has no data chunk"))?;
	if fmt.len() < 16 {
		return Err(Error::data_loss("wav file is not PCM encoded"));
	}
	let format = le16(&fmt[..2]);
	if format != 1 && format != 3 {
		return Err(Error::data_loss(
			"wav file is not PCM or IEEE-float encoded",
		));
	}
	Ok(WavView {
		format,
		channels: le16(&fmt[2..4]),
		sample_rate: le32(&fmt[4..8]),
		bits_per_sample: le16(&fmt[14..16]),
		pcm,
	})
}

/// Re-encode `view` as canonical mono PCM16 WAV when it is stereo
/// PCM16; `None` when `view` is already the caller's contract.
///
/// Stereo downmix averages each interleaved `i16` channel pair.
///
/// # Errors
///
/// Returns `data_loss` when the payload is not integral `i16` frames.
pub(crate) fn to_mono_pcm16(view: &WavView<'_>) -> Result<Option<Vec<u8>>> {
	if view.channels == 1 {
		return Ok(None);
	}
	if view.channels != 2 || view.bits_per_sample != 16 || !view.pcm.len().is_multiple_of(4) {
		return Err(Error::data_loss(format!(
			"wav clip is {} x {}-bit with {} payload bytes; only stereo PCM16 downmix is supported",
			view.channels,
			view.bits_per_sample,
			view.pcm.len()
		)));
	}
	let frames = view.pcm.len() / 4;
	let mut pcm = Vec::with_capacity(frames * 2);
	for frame in view.pcm.as_chunks::<4>().0 {
		let left = i16::from_le_bytes([frame[0], frame[1]]) as i32;
		let right = i16::from_le_bytes([frame[2], frame[3]]) as i32;
		pcm.extend_from_slice(&(((left + right) / 2) as i16).to_le_bytes());
	}

	let data_len = pcm.len() as u32;
	let byte_rate = view.sample_rate * 2;
	let mut out = Vec::with_capacity(44 + pcm.len());
	out.extend_from_slice(b"RIFF");
	out.extend_from_slice(&(36 + data_len).to_le_bytes());
	out.extend_from_slice(b"WAVEfmt ");
	out.extend_from_slice(&16_u32.to_le_bytes());
	out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
	out.extend_from_slice(&1_u16.to_le_bytes()); // mono
	out.extend_from_slice(&view.sample_rate.to_le_bytes());
	out.extend_from_slice(&byte_rate.to_le_bytes());
	out.extend_from_slice(&2_u16.to_le_bytes()); // block align
	out.extend_from_slice(&16_u16.to_le_bytes()); // bits
	out.extend_from_slice(b"data");
	out.extend_from_slice(&data_len.to_le_bytes());
	out.extend_from_slice(&pcm);
	Ok(Some(out))
}

fn le16(bytes: &[u8]) -> u16 {
	u16::from_le_bytes([bytes[0], bytes[1]])
}

fn le32(bytes: &[u8]) -> u32 {
	u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[cfg(test)]
#[path = "../../../test/rs/audio/test_wav.rs"]
mod test_wav;
