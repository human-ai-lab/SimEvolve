from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, final

import torch
from torch import Tensor

from fairseq2.data.data_pipeline import read_sequence
from fairseq2.datasets import DataPipelineReader, DataReader
from fairseq2.device import Device, SupportsDeviceTransfer
from fairseq2.gang import Gangs


@dataclass
class STBatch(SupportsDeviceTransfer):
    """A speech-to-text batch consumed by the training unit."""
    ids: Tensor
    sample_ids: list[str]
    source: list[Tensor]
    source_lens: Tensor
    target_audio: list[Tensor | None] | None
    source_texts: list[str]
    target_texts: list[str]
    src_langs: list[str]
    tgt_langs: list[str]
    speakers: list[str]

    def to(self, device: Device, *, non_blocking: bool = False) -> None:
        self.ids = self.ids.to(device, non_blocking=non_blocking)
        self.source_lens = self.source_lens.to(device, non_blocking=non_blocking)
        self.source = [x.to(device, non_blocking=non_blocking) for x in self.source]

        if self.target_audio is not None:
            self.target_audio = [
                None if x is None else x.to(device, non_blocking=non_blocking)
                for x in self.target_audio
            ]


@dataclass(kw_only=True)
class STTrainDatasetConfig:
    """Configuration for TSV-manifest speech-to-text training data."""
    manifest_root: Path = field(default_factory=Path)
    audio_root: Path | None = None
    splits: str = "train"
    sample_rate: int = 16_000
    filter_min_len: float = 0.0
    max_source_frames: int | None = None
    max_num_frames_per_batch: int | None = None
    shuffle_window: int = 10_000
    batch_size: int = 8
    prefetch: int = 4


@final
class STTrainDataset:
    # mandatory columns
    KEY_ID, KEY_AUDIO, KEY_N_FRAMES = "id", "audio", "n_frames"
    KEY_TGT_TEXT = "tgt_text"

    # optional columns
    KEY_SPEAKER, KEY_SRC_TEXT = "speaker", "src_text"
    KEY_SRC_LANG, KEY_TGT_LANG = "src_lang", "tgt_lang"
    KEY_TGT_AUDIO = "target_audio"

    DEFAULT_SPEAKER = DEFAULT_SRC_TEXT = DEFAULT_LANG = ""

    def __init__(self, config: STTrainDatasetConfig) -> None:
        self.config = config
        self._samples = self._load_samples()

    def create_reader(
        self,
        gangs: Gangs,
        *,
        is_train: bool = True,
        seed: int | None = None,
        num_accumulate: int = 1,
    ) -> DataReader[STBatch]:
        """Create a fairseq2 data reader for distributed training/evaluation."""
        builder = read_sequence(self._samples)

        if gangs.dp.size > 1:
            builder.shard(gangs.dp.rank, gangs.dp.size, allow_uneven=True)

        if is_train and self.config.shuffle_window > 0:
            builder.shuffle(self.config.shuffle_window, seed=seed)

        builder.map(self._prepare_example)
        if self.config.max_num_frames_per_batch is not None:
            builder.dynamic_bucket(
                self.config.max_num_frames_per_batch,
                fn=lambda example: example["source_len"],
                min_num_examples=1,
                max_num_examples=self.config.batch_size,
                drop_remainder=is_train,
            )
        else:
            builder.bucket(self.config.batch_size, drop_remainder=is_train)
        builder.map(self._to_batch)

        if self.config.prefetch > 0:
            builder.prefetch(self.config.prefetch)

        return DataPipelineReader(
            builder.and_return(),
            gangs,
            num_accumulate=num_accumulate,
            drop_remainder=is_train,
        )

    def _load_samples(self) -> list[dict[str, str]]:
        samples: list[dict[str, str]] = []

        for split in self._split_names:
            tsv_path = self.config.manifest_root / f"{split}.tsv"

            if not tsv_path.is_file():
                raise FileNotFoundError(f"Dataset manifest not found: {tsv_path}")

            with tsv_path.open() as f:
                reader = csv.DictReader(
                    f,
                    delimiter="\t",
                    quotechar=None,
                    doublequote=False,
                    lineterminator="\n",
                    quoting=csv.QUOTE_NONE,
                )
                split_samples = [dict(row) for row in reader]

            if self.config.filter_min_len > 0:
                min_frames = int(self.config.sample_rate * self.config.filter_min_len)
                split_samples = [
                    sample
                    for sample in split_samples
                    if int(sample[self.KEY_N_FRAMES]) >= min_frames
                ]

            if self.config.max_source_frames is not None:
                split_samples = [
                    sample
                    for sample in split_samples
                    if int(sample[self.KEY_N_FRAMES]) <= self.config.max_source_frames
                ]

            samples.extend(split_samples)

        if not samples:
            raise ValueError(
                f"Empty ST dataset manifest(s) for split(s): {self.config.splits}"
            )

        return samples

    def _prepare_example(self, sample: dict[str, str]) -> dict[str, Any]:
        source_path = self._resolve_audio_path(sample[self.KEY_AUDIO])
        source = self._load_audio(source_path)

        target_audio = None
        target_audio_name = sample.get(self.KEY_TGT_AUDIO)
        if target_audio_name:
            target_audio = self._load_audio(self._resolve_audio_path(target_audio_name))

        return {
            "id": sample[self.KEY_ID],
            "source": source,
            "source_len": source.shape[0],
            "target_audio": target_audio,
            "source_text": sample.get(self.KEY_SRC_TEXT, self.DEFAULT_SRC_TEXT),
            "target_text": sample.get(self.KEY_TGT_TEXT, ""),
            "speaker": sample.get(self.KEY_SPEAKER, self.DEFAULT_SPEAKER),
            "src_lang": sample.get(self.KEY_SRC_LANG, self.DEFAULT_LANG),
            "tgt_lang": sample.get(self.KEY_TGT_LANG, self.DEFAULT_LANG),
        }

    def _to_batch(self, examples: list[dict[str, Any]]) -> STBatch:
        examples = sorted(examples, key=lambda item: item["source_len"], reverse=True)

        target_audio = [item["target_audio"] for item in examples]
        if all(item is None for item in target_audio):
            target_audio = None

        return STBatch(
            ids=torch.arange(len(examples), dtype=torch.long),
            sample_ids=[item["id"] for item in examples],
            source=[item["source"] for item in examples],
            source_lens=torch.tensor(
                [item["source_len"] for item in examples], dtype=torch.long
            ),
            target_audio=target_audio,
            source_texts=[item["source_text"] for item in examples],
            target_texts=[item["target_text"] for item in examples],
            src_langs=[item["src_lang"] for item in examples],
            tgt_langs=[item["tgt_lang"] for item in examples],
            speakers=[item["speaker"] for item in examples],
        )

    def _resolve_audio_path(self, pathname: str) -> Path:
        path = Path(pathname)

        if path.is_absolute():
            return path

        audio_root = self.config.audio_root or self.config.manifest_root

        return audio_root / path

    def _load_audio(self, path: Path) -> Tensor:
        waveform, sample_rate = _load_audio_file(path)

        if waveform.ndim == 2:
            waveform = waveform.mean(dim=0)

        if sample_rate != self.config.sample_rate:
            waveform = _resample(waveform, sample_rate, self.config.sample_rate)

        return waveform

    @property
    def _split_names(self) -> list[str]:
        return [split.strip() for split in self.config.splits.split(",") if split.strip()]


def _load_audio_file(path: Path) -> tuple[Tensor, int]:
    try:
        import soundfile as sf
    except (ImportError, OSError):
        sf = None

    if sf is not None:
        array, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(array).transpose(0, 1).contiguous()

        return waveform, int(sample_rate)

    try:
        import torchaudio
    except (ImportError, OSError):
        torchaudio = None

    if torchaudio is not None:
        waveform, sample_rate = torchaudio.load(str(path))
        return waveform.float(), int(sample_rate)

    raise RuntimeError("Audio loading requires soundfile or torchaudio.")


def _resample(waveform: Tensor, source_rate: int, target_rate: int) -> Tensor:
    try:
        import torchaudio
    except (ImportError, OSError) as ex:
        raise RuntimeError(
            "Audio resampling requires torchaudio when manifest sample rates differ."
        ) from ex

    return torchaudio.functional.resample(waveform, source_rate, target_rate)


def open_st_train_dataset(config: STTrainDatasetConfig) -> STTrainDataset:
    """Open a TSV-manifest speech-to-text training dataset."""

    config.manifest_root = config.manifest_root.expanduser().resolve()

    if config.audio_root is not None:
        config.audio_root = config.audio_root.expanduser().resolve()

    return STTrainDataset(config)
