from __future__ import annotations

import logging
import unicodedata


LOGGER = logging.getLogger(__name__)


class JapaneseTextPreprocessor:
    def __init__(self) -> None:
        try:
            import fugashi
        except ImportError as exc:
            raise RuntimeError(
                "Japanese TTS preprocessing requires `fugashi` and `unidic-lite`. "
                "Install project dependencies with `uv sync`."
            ) from exc
        self._tagger = fugashi.Tagger()

    def to_katakana(self, text: str) -> str:
        if not text:
            return text

        pieces: list[str] = []
        for word in self._tagger(text):
            surface = str(word)
            if not surface:
                continue
            if surface.isspace() or _is_punctuation(surface):
                pieces.append(surface)
                continue

            reading = _reading_from_feature(word.feature)
            if not reading or reading == "*":
                LOGGER.warning("Falling back to Japanese TTS surface form: %s", surface)
                pieces.append(surface)
                continue

            pieces.append(_hiragana_to_katakana(reading))
        return "".join(pieces)


def _reading_from_feature(feature) -> str | None:
    for name in ("kana", "pron", "pronBase", "orthBase"):
        value = getattr(feature, name, None)
        if value:
            return str(value)
    if isinstance(feature, (tuple, list)):
        for index in (7, 8, 6):
            if len(feature) > index and feature[index] not in (None, "*"):
                return str(feature[index])
    return None


def _hiragana_to_katakana(text: str) -> str:
    converted = []
    for char in text:
        codepoint = ord(char)
        if 0x3041 <= codepoint <= 0x3096:
            converted.append(chr(codepoint + 0x60))
        else:
            converted.append(char)
    return "".join(converted)


def _is_punctuation(text: str) -> bool:
    return all(unicodedata.category(char).startswith(("P", "S")) for char in text)
