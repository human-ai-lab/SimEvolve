from __future__ import annotations

import logging
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import torch
import torchaudio.functional as F
from simuleval.agents import SpeechToTextAgent
from simuleval.agents.actions import ReadAction, WriteAction
from simuleval.agents.states import AgentStates
from simuleval.utils import entrypoint
from transformers import StoppingCriteriaList

from st_backbone.model import (
    CarelessWhisperEncoderCacheState,
    DecodeConfig,
    StopOnTokens,
    _decode_generation_kwargs,
    create_st_model,
)
from stream_eval.processor.naive_processor_dialogue import (
    _load_model_config,
    _make_decode_config,
    _normalize_incremental_text,
    _resolve_checkpoint_path,
)
from simulstream.server.speech_processors import SAMPLE_RATE

logger = logging.getLogger(__name__)


@entrypoint
class SwiftSTNaivePolicy(SpeechToTextAgent):
    """SimulEval speech-to-text policy using SwiftST prefix continuation."""

    _model: ClassVar[torch.nn.Module | None] = None
    _model_device: ClassVar[torch.device | None] = None
    _decode_config: ClassVar[DecodeConfig | None] = None
    _loaded_signature: ClassVar[tuple | None] = None

    def __init__(self, args: Namespace) -> None:
        self.source_language = args.source_language
        self.target_language = args.target_language
        self.use_speech_encoder_kv_cache = args.use_speech_encoder_kv_cache
        self._speech_encoder_cache_state: CarelessWhisperEncoderCacheState | None = None
        self._speech_context_audio: torch.Tensor | None = None
        self._processed_source_samples = 0
        self._history_text: list[str] = []
        self._finished = False

        super().__init__(args)
        self._load_model(args)

    @staticmethod
    def add_args(parser: ArgumentParser) -> None:
        parser.add_argument("--model-config", required=True)
        parser.add_argument("--checkpoint", default=None)
        parser.add_argument("--source-language", "--source-lang", default="en")
        parser.add_argument("--target-language", "--target-lang", default="zh")
        parser.add_argument("--prompt-path", default=None)
        parser.add_argument("--use-speech-encoder-kv-cache", action="store_true")
        parser.add_argument("--beam-size", type=int, default=4)
        parser.add_argument("--max-new-tokens", type=int, default=128)

    @classmethod
    def _load_model(cls, args: Namespace) -> None:
        signature = (
            Path(args.model_config).expanduser().as_posix(),
            Path(args.checkpoint).expanduser().as_posix() if args.checkpoint else None,
            args.prompt_path,
            args.device,
            args.beam_size,
            args.max_new_tokens,
        )
        if cls._model is not None and cls._loaded_signature == signature:
            return

        config = SimpleNamespace(model_config=args.model_config)
        if args.prompt_path:
            config.model_config_overrides = {"prompt_path": Path(args.prompt_path)}

        model_config = _load_model_config(Path(args.model_config), config)
        model_config.decode = _make_decode_config(
            {
                "beam_num": args.beam_size,
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
                "temperature": 0.0,
            },
            model_config.decode,
        )

        device = torch.device(args.device)
        logger.info("Loading SwiftST model on %s.", device)
        model = create_st_model(model_config)

        if args.checkpoint:
            checkpoint_path = _resolve_checkpoint_path(Path(args.checkpoint))
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            logger.info("Loaded SwiftST checkpoint: %s", checkpoint_path)

        model.to(device)
        model.eval()

        cls._model = model
        cls._model_device = device
        cls._decode_config = model_config.decode
        cls._loaded_signature = signature

    def to(self, device: str, *args, **kwargs) -> None:
        if self._model is None:
            return

        target_device = torch.device(device)
        if self._model_device != target_device:
            self._model.to(target_device)
            self.__class__._model_device = target_device

    def reset(self) -> None:
        super().reset()
        self._clear_speech_encoder_cache_state()
        self._speech_context_audio = None
        self._processed_source_samples = 0
        self._history_text.clear()
        self._finished = False

    @torch.no_grad()
    def policy(self, states: AgentStates | None = None):
        states = states or self.states
        if self._finished:
            return WriteAction("", finished=True)

        source_samples = states.source
        if len(source_samples) <= self._processed_source_samples:
            if states.source_finished:
                self._finished = True
                return WriteAction("", finished=True)
            return ReadAction()

        chunk = source_samples[self._processed_source_samples :]
        self._processed_source_samples = len(source_samples)
        self._append_chunk(chunk, states.source_sample_rate or SAMPLE_RATE)

        if self._speech_context_audio is None or self._speech_context_audio.numel() == 0:
            if states.source_finished:
                self._finished = True
                return WriteAction("", finished=True)
            return ReadAction()

        if self._model is None:
            raise RuntimeError("SwiftST model is not loaded.")

        tokens = self._generate_continuation(self._speech_context_audio)
        text = _normalize_incremental_text(
            self._model.decode(tokens)[0],
            self.target_language,
        )
        if text:
            self._history_text.append(text)
            finished = bool(states.source_finished)
            if finished:
                self._finished = True
            return WriteAction(text, finished=finished)

        if states.source_finished:
            self._finished = True
            return WriteAction("", finished=True)

        return ReadAction()

    def _append_chunk(self, chunk: list[float], sample_rate: int) -> None:
        if self._model_device is None:
            raise RuntimeError("SwiftST model is not loaded.")

        audio = torch.from_numpy(np.asarray(chunk, dtype=np.float32))
        if audio.ndim > 1:
            audio = audio.mean(dim=-1)

        if sample_rate != SAMPLE_RATE:
            audio = F.resample(audio, sample_rate, SAMPLE_RATE)

        audio = audio.to(self._model_device)
        self._speech_context_audio = (
            audio
            if self._speech_context_audio is None
            else torch.cat([self._speech_context_audio, audio], dim=0)
        )
        self._ensure_speech_encoder_cache_state()

    @torch.no_grad()
    def _generate_continuation(self, speech_audio: torch.Tensor) -> torch.Tensor:
        if self._model is None:
            raise RuntimeError("SwiftST model is not loaded.")

        speech_embeds = self._model.forward_adaptor(
            self._model.encode_speech(
                [speech_audio],
                encoder_cache_state=self._speech_encoder_cache_state,
            )
        )
        prompts = self._model._render_prompts(
            [self.source_language], [self.target_language]
        )
        tokenized = self._model._tokenize_prompts(prompts)
        wrapped_embeds = self._model.wrap_prompt(speech_embeds, tokenized)

        prefix = self._assistant_prefix()
        if prefix:
            prefix_ids = self._model.llm_tokenizer(
                prefix,
                add_special_tokens=False,
                return_tensors="pt",
            ).input_ids.to(self._model.device)
            if prefix_ids.numel() > 0:
                prefix_embeds = self._model.llm.get_input_embeddings()(prefix_ids)
                wrapped_embeds = torch.cat([wrapped_embeds, prefix_embeds], dim=1)

        cfg = self._decode_config or self._model.decode_config
        stopping = StoppingCriteriaList([StopOnTokens([self._model.eos_token_id])])

        outputs = self._model.llm.generate(
            inputs_embeds=wrapped_embeds,
            eos_token_id=[self._model.eos_token_id],
            pad_token_id=self._model.llm_tokenizer.pad_token_id,
            stopping_criteria=stopping,
            max_new_tokens=cfg.max_new_tokens,
            num_beams=cfg.beam_num,
            do_sample=False,
            min_length=cfg.min_length,
            return_dict_in_generate=True,
            output_logits=True,
            **_decode_generation_kwargs(cfg),
        )

        return outputs.sequences

    def _assistant_prefix(self) -> str:
        if not self._history_text:
            return ""

        if self.target_language in {"ja", "ko", "zh", "zh-cn", "zh-tw"}:
            return "".join(self._history_text)

        return " ".join(token for token in self._history_text if token) + " "

    def _ensure_speech_encoder_cache_state(self) -> None:
        if self.use_speech_encoder_kv_cache and self._speech_encoder_cache_state is None:
            if self._model is None:
                raise RuntimeError("SwiftST model is not loaded.")
            self._speech_encoder_cache_state = self._model.init_speech_encoder_cache_state()

    def _clear_speech_encoder_cache_state(self) -> None:
        if self._model is not None and self._speech_encoder_cache_state is not None:
            self._model.clear_speech_encoder_cache_state(self._speech_encoder_cache_state)

        self._speech_encoder_cache_state = None
