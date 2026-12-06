"""Earnings-21 earnings calls (Rev.com, Interspeech 2021).

180 flat members pinned at revdotcom/speech-datasets @c05ab6fd land
under earnings21/1.0.0: 44 mono MP3 calls, `*.nlp` word-timestamped
token transcripts, `*.wer_tag.json` entity sidecars, `*.rttm`
diarization files, and three metadata CSVs. First load writes
`extracted/index.csv` joining each call to its sector, duration,
native sample rate, eval-subset flag, speaker count, and
reconstructed transcript text. The supervised pair is a lazily
decoded [1, T] f32 mono MP3 waveform at the file's native rate ->
the sector index into `sectors`; `eval` marks the 11-file upstream
eval subset. Sample rates are heterogeneous (11,025-44,100 Hz) —
`sample_rates` carries each file's rate; resampling is downstream.
"""

import csv
from pathlib import Path

import oa

from .. import _native
from .._progress import resolve
from ..dataset import matrix

PACK = _native.pack_manifest("earnings21")


class Earnings21:
	"""Lazy [1, T] MP3 waveforms + [N] sectors/rates/eval flags."""

	def __init__(
		self,
		labels: "oa.Matrix",
		durations: "oa.Matrix",
		sample_rates: "oa.Matrix",
		eval_flags: "oa.Matrix",
		speaker_counts: "oa.Matrix",
		transcripts: "oa.Matrix",
		transcript_lengths: "oa.Matrix",
		clips: list,
		sectors: list,
		companies: list,
		pack_dir: Path,
		engine: "oa.Runtime",
	):
		self._labels = labels
		self._durations = durations
		self._sample_rates = sample_rates
		self._eval = eval_flags
		self._speaker_counts = speaker_counts
		self._transcripts = transcripts
		self._transcript_lengths = transcript_lengths
		self._clips = clips
		self._sectors = sectors
		self._companies = companies
		self._pack_dir = pack_dir
		self._engine = engine

	@classmethod
	def load(
		cls,
		engine: "oa.Runtime | None" = None,
		split: str = "train",
		cache_dir=None,
		progress=True,
	) -> "Earnings21":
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
		with open(extracted / "sectors.txt") as handle:
			sectors = [line.strip() for line in handle]
		with open(extracted / "companies.txt") as handle:
			companies = [line.strip() for line in handle]
		resolved = engine if engine is not None else oa.Runtime.current()
		return cls(
			matrix(fields["labels"], resolved),
			matrix(fields["durations"], resolved),
			matrix(fields["sample_rates"], resolved),
			matrix(fields["eval"], resolved),
			matrix(fields["speaker_counts"], resolved),
			matrix(fields["transcripts"], resolved),
			matrix(fields["transcript_lengths"], resolved),
			clips,
			sectors,
			companies,
			pack_dir,
			resolved,
		)

	def __len__(self) -> int:
		return len(self._clips)

	@property
	def sectors(self) -> list:
		"""Sorted sector names; label index `i` names `sectors[i]`."""
		return self._sectors

	@property
	def companies(self) -> list:
		"""Sorted company names in the corpus."""
		return self._companies

	@property
	def labels(self) -> "oa.Matrix":
		"""[N] f32 sector index matrix into `sectors`."""
		return self._labels

	@property
	def durations(self) -> "oa.Matrix":
		"""[N] f32 call durations in seconds."""
		return self._durations

	@property
	def sample_rates(self) -> "oa.Matrix":
		"""[N] f32 native sample rates in Hz."""
		return self._sample_rates

	@property
	def eval(self) -> "oa.Matrix":
		"""[N] f32 eval-subset flags (1 = upstream eval member)."""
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
		"""Lazily decode call `index` to a [1, T] f32 mono waveform."""
		return self.get_item(index)

	def get_item(self, index: int) -> "oa.Matrix":
		"""Lazily decode call `index` to a [1, T] f32 mono waveform
		at its native sample rate."""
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
				token, speaker, ts, end_ts, punct, case, _, _ = line.split("|")
				text = token
				if case == "UC":
					text = token[:1].upper() + token[1:]
				elif case == "CA":
					text = token.upper()
				rows.append(
					(
						text + punct,
						int(speaker),
						float(ts) if ts else None,
						float(end_ts) if end_ts else None,
					)
				)
		return rows

	def get_sample(self, index: int):
		"""(waveform, sector index) pair for one call."""
		return self.get_item(index), (
			self._labels.slice(0, index, index + 1).reshape([1])
		)
