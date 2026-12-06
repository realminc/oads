"""Earnings-22 accented-English earnings calls (Rev.com).

252 flat members pinned at revdotcom/speech-datasets @c05ab6fd land
under earnings22/1.0.0: 125 mono MP3 calls (Git LFS media), `*.nlp`
word-timestamped token transcripts, `metadata.csv`, and LICENSE.md.
First load writes `extracted/index.csv` joining each call to its
major dialect family, country, duration, native sample rate,
eval-subset flag, speaker count, and reconstructed transcript text.
The supervised pair is a lazily decoded [1, T] f32 mono MP3 waveform
at the file's native rate -> the dialect index into `dialects`;
`eval` marks the 10-file upstream subset10 accent benchmark. Sample
rates are heterogeneous — `sample_rates` carries each file's rate;
resampling is downstream.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("earnings22")


class Earnings22:
	"""Lazy [C, T] MP3 waveforms + [N] dialect/country/eval ids."""

	def __init__(
		self,
		labels: "oa.Matrix",
		country_ids: "oa.Matrix",
		durations: "oa.Matrix",
		sample_rates: "oa.Matrix",
		channels: "oa.Matrix",
		eval_flags: "oa.Matrix",
		speaker_counts: "oa.Matrix",
		transcripts: "oa.Matrix",
		transcript_lengths: "oa.Matrix",
		clips: list,
		dialects: list,
		countries: list,
		pack_dir: Path,
		engine: "oa.Runtime",
	):
		self._labels = labels
		self._country_ids = country_ids
		self._durations = durations
		self._sample_rates = sample_rates
		self._channels = channels
		self._eval = eval_flags
		self._speaker_counts = speaker_counts
		self._transcripts = transcripts
		self._transcript_lengths = transcript_lengths
		self._clips = clips
		self._dialects = dialects
		self._countries = countries
		self._pack_dir = pack_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		split: str = "train",
		cache_dir=None,
		progress=True,
	) -> "Earnings22":
		"""Fetch, verify, and index the pack (unsplit corpus).

		progress=True renders the download bar; a callable receives
		(file, fetched, total) samples instead.
		"""
		fields = _native.load(
			PACK["name"],
			split=split,
			cache_dir=str(Path(cache_dir)) if cache_dir else None,
			progress=resolve(progress),
		)
		root = Path(cache_dir) if cache_dir else Path(_native.data_root())
		pack_dir = root / PACK["name"] / PACK["version"]
		extracted = pack_dir / "extracted"
		with open(extracted / "index.csv", newline="") as handle:
			clips = [row[0] for row in csv.reader(handle)]
		with open(extracted / "dialects.txt") as handle:
			dialects = [line.strip() for line in handle]
		with open(extracted / "countries.txt") as handle:
			countries = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["labels"], resolved),
			matrix(fields["country_ids"], resolved),
			matrix(fields["durations"], resolved),
			matrix(fields["sample_rates"], resolved),
			matrix(fields["channels"], resolved),
			matrix(fields["eval"], resolved),
			matrix(fields["speaker_counts"], resolved),
			matrix(fields["transcripts"], resolved),
			matrix(fields["transcript_lengths"], resolved),
			clips,
			dialects,
			countries,
			pack_dir,
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def dialects(self) -> list:
		"""Sorted dialect families; label index `i` names
		`dialects[i]`."""
		return self._dialects

	@property
	def countries(self) -> list:
		"""Sorted country names; country index `i` names
		`countries[i]`."""
		return self._countries

	@property
	def labels(self) -> "oa.Matrix":
		"""[N] f32 dialect-family index matrix into `dialects`."""
		return self._labels

	@property
	def country_ids(self) -> "oa.Matrix":
		"""[N] f32 country index matrix into `countries`."""
		return self._country_ids

	@property
	def durations(self) -> "oa.Matrix":
		"""[N] f32 call durations in seconds."""
		return self._durations

	@property
	def sample_rates(self) -> "oa.Matrix":
		"""[N] f32 native sample rates in Hz."""
		return self._sample_rates

	@property
	def channels(self) -> "oa.Matrix":
		"""[N] f32 channel counts (1 mono, 2 joint stereo)."""
		return self._channels

	@property
	def eval(self) -> "oa.Matrix":
		"""[N] f32 eval-subset flags (1 = subset10 member)."""
		return self._eval

	@property
	def speaker_counts(self) -> "oa.Matrix":
		"""[N] f32 unique-speaker counts."""
		return self._speaker_counts

	@property
	def transcripts(self) -> "oa.Matrix":
		"""[N, K] f32 reconstructed transcript bytes, zero-padded."""
		return self._transcripts

	@property
	def transcript_lengths(self) -> "oa.Matrix":
		"""[N] f32 transcript byte lengths."""
		return self._transcript_lengths

	def clip_id(self, index: int) -> str:
		"""Call file stem for one row."""
		return self._clips[index]

	def waveform(self, index: int) -> "oa.Matrix":
		"""Lazily decode call `index` to a [C, T] f32 waveform."""
		return self.get_item(index)

	def get_item(self, index: int) -> "oa.Matrix":
		"""Lazily decode call `index` to a [C, T] f32 waveform at
		its native sample rate (mono or joint stereo)."""
		audio = oa.audio.decode_file(
			str(self._pack_dir / f"{self._clips[index]}.mp3"),
			self._engine,
		)
		return audio.as_matrix()

	def tokens(self, index: int) -> list:
		"""Parsed `.nlp` token rows for call `index`: (text, speaker,
		start_s, end_s) tuples; missing timestamps are None."""
		rows = []
		with open(self._pack_dir / f"{self._clips[index]}.nlp") as handle:
			next(handle)
			for line in handle:
				line = line.rstrip("\n")
				if not line:
					continue
				token, speaker, ts, end_ts, punct, prepunct, case, _ = line.split("|")
				text = token
				if case == "UC":
					text = token[:1].upper() + token[1:]
				elif case == "CA":
					text = token.upper()
				rows.append(
					(
						prepunct + text + punct,
						int(speaker),
						float(ts) if ts else None,
						float(end_ts) if end_ts else None,
					)
				)
		return rows

	def get_sample(self, index: int):
		"""(waveform, dialect index) pair for one call."""
		return self.get_item(index), (
			self._labels.slice(0, index, index + 1).reshape([1])
		)
